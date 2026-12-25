# Design

## Context

See `proposal.md` for motivation. Current relevant state:

- `pydantic-ai` is pinned at `>=2.0.0,<3.0` (installed: 2.82.0) and already
  ships OpenTelemetry instrumentation:
  - `pydantic_ai.capabilities.Instrumentation` (an `AbstractCapability`) and
    `Agent.instrument` / `Agent.instrument_all()` apply to `Agent` runs.
  - `InstrumentationSettings` (`pydantic_ai.models.instrumented` or re-exported
    from `pydantic_ai`) carries `tracer_provider`, `include_content`,
    `include_binary_content`, `include_message_history`,
    `include_model_request_parameters`, and `version`.
  - `pydantic_ai.direct.model_request*` accepts an `instrument=` parameter
    (`InstrumentationSettings | bool | None`); `None` falls back to any global
    Logfire instrumentation setting, `False` disables instrumentation.
- Span emission follows OpenTelemetry GenAI semantic conventions (`gen_ai.*`
  attributes), with spans for agent runs, model requests, tool calls/
  executions, and MCP tool calls.
- `QAAgent` (`src/docoracle/backends/agent.py`) builds
  `Agent(..., capabilities=[self.loop_guard])` in `__init__`. Tools call
  `StructuredLLMClient` (`src/docoracle/api/structured_llm_client.py`), whose
  direct pydantic-ai calls (`model_request_sync`, `model_request`,
  `model_request_stream_sync`, `model_request_stream`) and cached structured
  `Agent` currently pass no instrumentation; pass `instrument=False` when
  tracing is disabled to prevent an unrelated global Logfire setup from turning
  instrumentation on implicitly.
- `opentelemetry-sdk` and `opentelemetry-exporter-otlp-proto-http` are present
  in the venv only transitively through `pydantic-ai[logfire]`.
- Entry points: FastAPI app owns a `lifespan` in
  `src/docoracle/server/main.py` (currently only MCP lifecycle); CLI commands in
  `src/docoracle/cli.py` load config per invocation and currently have no
  lifecycle wrapper for observability.
- Configuration is validated by pydantic models in
  `src/docoracle/core/config.py`; `Config.from_yaml` resolves `${VAR}` syntax
  recursively before validation, so `tracing.endpoint: ${TRACES_URL}` works
  without new code.

## Goals / Non-Goals

**Goals:**

- Opt-in OTLP/HTTP export to any collector (Grafana Tempo, OTel Collector).
- Cover the pydantic-ai behavior: agent runs, model requests, tool calls,
  retrieval/summary sub-LLM calls, and engine-backend model requests.
- Safe defaults: disabled unless configured, content off unless opted in,
  export failures never fail requests.
- One tracer provider per process, with flush/shutdown on server and CLI exit.
- Tests never contact a real collector.

**Non-Goals:**

- OTLP/gRPC transport (HTTP exporter only; gRPC can be added later if needed).
- Custom auth headers, Grafana Cloud credentials, or Tempo-specific query/provisioning.
- FastAPI request spans, httpx instrumentation, SQLite/embedding spans, or
  manual retrieval spans; only pydantic-ai instrumentation is in scope.
- `logfire` SaaS export or logfire SDK configuration; only `InstrumentationSettings`
  and OTel SDK/exporter are used.
- Sampling of individual spans; sampling is trace-level only.
- Runtime config reload for tracing; changing tracing settings requires restart.

## Decisions

### OTLP/HTTP as the only transport

Use `OTLPSpanExporter` from `opentelemetry-exporter-otlp-proto-http` with the
configured URL (default `http://localhost:4318/v1/traces`, e.g.
`http://atlas:4318/v1/traces` for Tempo). HTTP is proxy/firewall friendly and
already installed in this environment; gRPC would add another dependency and
deployment requirement for no benefit at DocOracle's trace volume.

*Alternatives considered:* OTLP/gRPC — rejected for this change (can be added
later without changing config shape since the endpoint is explicit); Logfire
cloud SDK — rejected as it introduces an external SaaS dependency and is not
needed to reach Tempo.

### Top-level `tracing` config block

```yaml
tracing:
  enabled: false
  endpoint: http://localhost:4318/v1/traces
  service_name: docoracle
  include_content: false
  sample_ratio: 1.0
```

- `endpoint`: validated HTTP/HTTPS URL with a host; `${VAR}` resolved by the
  existing YAML pass.
- `service_name`: non-empty after stripping; exported as the OTel resource
  attribute `service.name`, plus `service.version` from the package version.
- `include_content`: maps to pydantic-ai's `include_content`,
  `include_binary_content`, and `include_message_history`;
  `include_model_request_parameters` stays `False` to keep tool schemas out of
  spans even when content capture is on.
- `sample_ratio`: `ParentBased(TraceIdRatioBased(ratio))` so parent decisions
  are respected and all spans of a trace are sampled together.

`TracingConfig` defaults make the block optional, so existing configs are
unchanged. Config validation happens at load time; runtime reachability of the
collector is not checked at startup.

*Alternatives considered:* env-only OTel config (`OTEL_EXPORTER_OTLP_ENDPOINT`)
— rejected because DocOracle configures features through `config.yaml` with
`${VAR}` substitution, and pydantic validation gives clear errors; setting
`endpoint: ${OTEL_EXPORTER_OTLP_ENDPOINT}` covers env-driven deployments.

### Central tracing module with process-wide runtime

Add `src/docoracle/core/tracing.py` with:

- `configure_tracing(config: TracingConfig) -> TracingRuntime | None`:
  idempotent. Returns `None` when disabled. Otherwise creates a
  `TracerProvider` (resource attributes, sampler) with a
  `BatchSpanProcessor(OTLPSpanExporter(endpoint=...))`, installs it as the
  global tracer provider (so pydantic-ai/lib spans use it), builds
  `InstrumentationSettings`, and caches the runtime.
- `get_instrumentation_settings() -> InstrumentationSettings | None`:
  returns the configured settings (or `None` when tracing is off/not
  configured).
- `shutdown_tracing() -> None`: flushes then shuts down the provider and clears
  module state (needed for clean process exit and test isolation).
- A helper/context manager used by CLI and test fixtures (`tracing_session`) to
  configure from config and guarantee shutdown.

Components consult `get_instrumentation_settings()` when they construct agents
or issue direct model calls; if the runtime is not initialized, `QAAgent` and
`StructuredLLMClient` call `configure_tracing(config.tracing)` first so direct
library/test construction with tracing enabled still works. Invalid/repeated
configurations reuse the existing runtime (one provider per process); tests
call `shutdown_tracing()` in fixtures before switching configs.

*Alternatives considered:* passing `InstrumentationSettings` through every
constructor/factory — more churn in call sites and easy to miss one; OTel global
provider only — makes direct calls still need explicit `instrument=settings`
and complicates tests. Module-level runtime with idempotent configure/shutdown is
small and matches how `request_log` paths are config-driven.

### Explicit instrumentation wiring

- `QAAgent.__init__`: when settings are present, append
  `Instrumentation(settings=settings)` to `Agent(capabilities=[...])` alongside
  `ToolLoopGuard`. Existing tools/MCP toolsets are traced automatically.
- `StructuredLLMClient`: cache `self._instrumentation = settings or False`;
  pass `instrument=self._instrumentation` (when enabled, the settings; when
  disabled, `False` to avoid implicit Logfire fallback) to all direct
  `model_request*` calls, and add `Instrumentation(settings=...)` as a
  capability on the cached structured-output `Agent` when enabled.
- Do not use `Agent.instrument_all()`: it mutates process-global class state,
  which leaks between tests and does not cover direct calls anyway.

### Best-effort export and lifecycle

`OTLPSpanExporter` does not connect at construction; `BatchSpanProcessor`
exports on a background thread, so requests never wait on the collector. OTel's
exporter logs failures through logging; no exception propagates to request
handlers. Startup with an unreachable endpoint succeeds.

Lifecycle ownership:

- FastAPI `lifespan` (`server/main.py`): call `configure_tracing` at startup
  (alongside existing MCP setup) and `shutdown_tracing()` in `finally` so
  pending spans flush on graceful shutdown.
- CLI (`cli.py`): wrap command execution (ask/search/ingest and any others that
  create agents/clients) so tracing is configured from the loaded config and
  shutdown runs in `finally`; `--debug` log level stays unchanged. Because
  components also self-configure, forgetting to wrap a new command still
  produces traces; the `atexit` fallback below flushes them at interpreter exit.
  Register an `atexit` fallback for `shutdown_tracing` to flush on ordinary
  interpreter exit.

*Alternatives considered:* per-request provider — far too expensive (exporter
thread per request) and loses batching; relying on process exit without
shutdown — batched spans in the last export interval would be lost on server
SIGTERM.

### Dependencies

Add `opentelemetry-sdk` and `opentelemetry-exporter-otlp-proto-http` explicitly
to `pyproject.toml` dependencies. They are already installed transitively, so
no new transitive tree in practice, but the code imports them directly and
should not break if the `logfire` extra changes.

## Risks / Trade-offs

- **Content leakage** → defaults keep `include_content: false`; docs warn that
  enabling it exports prompts, answers, and tool data to the collector; tests
  assert absence of content attributes under the default.
- **Collector outage adds noise / memory** → `BatchSpanProcessor` has a bounded
  queue and drops spans when full; errors are logged, never raised. Tests use a
  failing exporter to prove requests still succeed.
- **Global provider and tests interfering** → `shutdown_tracing()` resets module
  state; tests configure with injected `InMemorySpanExporter` (internal factory
  parameter or monkeypatched exporter class) and never use real network.
- **Direct model calls get double-span if Logfire also configured** → passing
  an explicit `InstrumentationSettings` (or `False`) overrides the Logfire
  global fallback.
- **Span attribute size** → tool schemas/instructions are omitted via
  `include_model_request_parameters=False` and message history only when
  content capture is on; typical metadata spans stay small.
- **Sampling hides data** → default ratio is `1.0`; sampling is explicit opt-in
  and trace-consistent.
- **Tracing adds latency on disabled path** → disabled path returns before
  importing/constructing any exporter; only a settings lookup occurs during
  agent/client construction.

## Migration Plan

1. Add `TracingConfig` and top-level `tracing` to `src/docoracle/core/config.py`
   (default disabled).
2. Add explicit OpenTelemetry SDK/exporter dependencies to `pyproject.toml` and
   lockfile.
3. Add `src/docoracle/core/tracing.py` (configure/get settings/shutdown,
   in-memory exporter injection for tests).
4. Instrument `QAAgent` and `StructuredLLMClient`.
5. Own lifecycle in FastAPI `lifespan` and CLI command wrapper.
6. Update `config.yaml`, `.env.example`, `README.md`.

Rollback: set `tracing.enabled: false` or remove the block; no stored-data or
answer-schema changes. No data migration needed.
