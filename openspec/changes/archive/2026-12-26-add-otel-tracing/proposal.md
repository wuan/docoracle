# Proposal

## Why

DocOracle records per-request usage and a local SQLite request log, but there is
no way to see what happens inside a request: how many model turns the agent
took, which tools (built-in or MCP) were called and how long they took, or how
retrieval's summarization LLM calls nest under a tool call. Pydantic AI ships
native OpenTelemetry instrumentation and Grafana Tempo (or any OTLP collector)
ingests those spans; exporting traces makes agent behavior and latency
debuggable in an existing observability stack.

## What Changes

- **Add an optional `tracing` configuration block** with `enabled` (default
  `false`), `endpoint` (OTLP/HTTP traces URL, default
  `http://localhost:4318/v1/traces`), `service_name` (default `docoracle`),
  `include_content` (default `false`), and `sample_ratio` (default `1.0`).
  Invalid URLs, sample ratios outside `(0, 1]`, and empty service names fail
  at config load. `${VAR}` resolution is inherited from `Config.from_yaml`.
- **Add a tracing module** that builds an OpenTelemetry `TracerProvider` with an
  OTLP/HTTP span exporter and batched export once per process, configures
  pydantic-ai `InstrumentationSettings`, and flushes/shuts down cleanly.
- **Instrument pydantic-ai components**: agent runs (agent run, model request,
  tool-call/execution spans including MCP tools) and `StructuredLLMClient`'s
  direct model requests (chat, streaming, structured asks), so retrieval/summary
  LLM calls inside tools and engine-backend model calls appear in traces too.
- **Keep content off by default**: when `include_content` is false, spans carry
  timing, model names, token usage, tool names, and status, but not prompts,
  completions, tool arguments, or tool results. Setting it true explicitly
  opts into exporting that content.
- **Make export best-effort**: tracing disabled means no provider, no exporter,
  and no network calls; when enabled, exporter errors are logged and never fail
  ask, search, or ingest requests. The provider is flushed on FastAPI shutdown
  and at CLI exit.
- **Declare OTLP/HTTP dependencies explicitly** (`opentelemetry-sdk`,
  `opentelemetry-exporter-otlp-proto-http`) instead of relying on the
  transitive `pydantic-ai[logfire]` install.
- **Document configuration** in `config.yaml`, `.env.example`, and `README.md`.

No change to answers, retrieval, usage accounting, the request log, MCP
behavior, or existing configuration shape. Tracing is opt-in and works with
both the `agent` and `engine` backends.

## Capabilities

### New Capabilities

- `otel-tracing`: opt-in OpenTelemetry trace export configuration, span
  coverage for pydantic-ai agent and direct model calls, privacy defaults,
  best-effort export, and process lifecycle handling.

### Modified Capabilities

<!-- None: qa-agent, qa-engine, request-usage, and agent-mcp-tools behavior is
     unchanged; tracing adds observability without altering answers, usage, or
     MCP semantics. -->

## Impact

- **New**: `src/docoracle/core/tracing.py` (provider/exporter setup,
  pydantic-ai instrumentation settings, shutdown).
- `src/docoracle/core/config.py`: add `TracingConfig` and top-level `tracing`.
- `src/docoracle/backends/agent.py`: apply instrumentation to `QAAgent`'s agent.
- `src/docoracle/api/structured_llm_client.py`: instrument direct pydantic-ai
  model requests and the cached structured-output agent.
- `src/docoracle/server/main.py`: initialize tracing in the FastAPI lifespan and
  shut it down cleanly.
- `src/docoracle/cli.py`: initialize tracing and flush/shut down on exit.
- `pyproject.toml` / `uv.lock`: explicit OpenTelemetry SDK and OTLP HTTP
  exporter dependencies.
- `config.yaml`, `.env.example`, `README.md`: document the `tracing` block and
  privacy default.
- Tests: config validation, span emission with an in-memory exporter (never a
  real Tempo/collector), disabled-mode no-op, export-failure tolerance, and
  no-content default.
