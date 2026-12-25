# otel-tracing Specification

## Purpose

Makes agent and model activity observable by exporting OpenTelemetry traces from
the pydantic-ai components to a configurable OTLP/HTTP collector such as Grafana
Tempo, while keeping content capture off by default and export best-effort.

## Requirements

### Requirement: Tracing configuration

The system SHALL expose a top-level `tracing` configuration block with:
`enabled` (boolean, default `false`), `endpoint` (OTLP/HTTP traces URL, default
`http://localhost:4318/v1/traces`), `service_name` (non-empty string, default
`docoracle`), `include_content` (boolean, default `false`), and `sample_ratio`
(float in `(0, 1]`, default `1.0`). Existing configurations without a `tracing`
block MUST load unchanged.

#### Scenario: Omitted tracing block uses defaults
- **WHEN** a configuration omits `tracing`
- **THEN** tracing is disabled with endpoint `http://localhost:4318/v1/traces`,
  service name `docoracle`, content capture disabled, and sample ratio `1.0`

#### Scenario: Valid tracing block is accepted
- **WHEN** a configuration sets `tracing.enabled: true` and an HTTP or HTTPS
  `endpoint`
- **THEN** the configuration is accepted with those values

#### Scenario: Invalid endpoint is rejected
- **WHEN** `tracing.endpoint` is not an HTTP or HTTPS URL
- **THEN** configuration loading fails with an error identifying the endpoint

#### Scenario: Invalid sample ratio is rejected
- **WHEN** `tracing.sample_ratio` is `0`, negative, or greater than `1`
- **THEN** configuration loading fails with an error identifying `sample_ratio`

#### Scenario: Empty service name is rejected
- **WHEN** `tracing.service_name` is empty or whitespace-only
- **THEN** configuration loading fails with an error identifying `service_name`

#### Scenario: Environment variable in endpoint is resolved
- **WHEN** `tracing.endpoint` is `${TRACES_URL}` and that environment variable
  is set
- **THEN** the resolved endpoint is the environment variable's value

### Requirement: Disabled tracing is a no-op

When `tracing.enabled` is `false`, the system MUST NOT create a tracer provider
or exporter, MUST NOT send any telemetry, and MUST answer, search, and ingest
exactly as before with no dependency on a collector being reachable.

#### Scenario: No exporter or network activity when disabled
- **WHEN** tracing is disabled and requests are served
- **THEN** no spans are exported and no connection is attempted to the
  configured endpoint

#### Scenario: Responses are unchanged when disabled
- **WHEN** tracing is disabled and an ask, search, or ingest request completes
- **THEN** its response, usage, and request-log row match the behavior without
  the tracing feature, with a `null` trace id

#### Scenario: No trace context in logs when disabled
- **WHEN** tracing is disabled and application log records are emitted
- **THEN** they carry no OpenTelemetry trace or span identifier

### Requirement: Request-level spans

When tracing is enabled, each recorded ask, search, and ingest request SHALL be
covered by a request-level span that is the parent of that request's model and
tool spans. Requests that make no model calls MUST still emit the request span.
A failed request MUST produce a span whose status records the error. The
request's trace id MUST be a 32-hex-character lowercase identifier, and requests
whose trace is not sampled MUST not expose a trace id for correlation.

#### Scenario: Agent request spans share one trace
- **WHEN** tracing is enabled and an ask request using the agent backend runs
  model and tool calls
- **THEN** the request-level span is exported and the agent run, model, and
  tool spans are descendants of it with the same trace id

#### Scenario: Request without model calls is traced
- **WHEN** tracing is enabled and a BM25 search or fully cached ingest request
  completes without model calls
- **THEN** a request-level span is exported for that request

#### Scenario: Failed request is traced
- **WHEN** tracing is enabled and an ask request fails, for example because the
  agent exceeded its tool-call limit
- **THEN** the request-level span is exported with error status and the same
  trace id recorded on the request-log error row

#### Scenario: Sampled-out request exposes no trace id
- **WHEN** `tracing.sample_ratio` causes a request's trace not to be sampled
- **THEN** the request is not exported and its request-log row has a `null`
  trace id

### Requirement: Trace context in application logs

When tracing is enabled and a request-level or model/tool span is active, the
system SHALL include the active OpenTelemetry trace id and span id on Python
log records so server and CLI log lines can be correlated with exported traces.

#### Scenario: Server log line includes trace context
- **WHEN** tracing is enabled and the server logs an error while handling a
  request
- **THEN** the log line includes the active trace id and span id of that
  request's span

#### Scenario: CLI log line includes trace context
- **WHEN** tracing is enabled and a CLI command emits a log line during a
  traced request
- **THEN** the log line includes the active trace id and span id

### Requirement: Agent run spans

When tracing is enabled, an agent backend request SHALL emit spans covering the
agent run, each model request, and each tool execution (built-in tools,
retrieval/summarization sub-calls, and MCP tools). Spans MUST carry the
configured `service.name` resource attribute and include model name, tool name,
token usage where applicable, duration, and error status for failed calls.

#### Scenario: Agent run with a retrieval tool call emits spans
- **WHEN** tracing is enabled and the agent backend answers a question by
  calling the retrieval tool
- **THEN** exported spans include an agent run span, at least one model request
  span, and a tool execution span for the retrieval call

#### Scenario: MCP tool call is traced
- **WHEN** tracing is enabled and the agent invokes an MCP tool
- **THEN** the exported trace includes a tool execution span naming that tool
  under the agent run span

#### Scenario: Service name is applied
- **WHEN** `tracing.service_name` is `my-docoracle` and a trace is exported
- **THEN** every span in that trace carries resource attribute
  `service.name=my-docoracle`

### Requirement: Direct model request spans

When tracing is enabled, direct pydantic-ai model requests made by the LLM
client (chat, streaming, and structured-output calls) SHALL emit spans. A direct
model call made while an agent tool span is active MUST be nested under that
active span; direct calls outside an agent run (for example the engine backend)
MUST still emit their own spans.

#### Scenario: Summarization call nests under the tool span
- **WHEN** tracing is enabled and a tool handler invokes the LLM client while
  serving an agent request
- **THEN** the model request span is a child of the enclosing tool execution span

#### Scenario: Engine backend model call is traced
- **WHEN** tracing is enabled, the engine backend is selected, and a question is
  answered
- **THEN** the direct model request emits a span with the model name and duration

### Requirement: Content capture is off by default

Unless `tracing.include_content` is explicitly `true`, exported spans MUST NOT
contain prompts, completions, message history, tool arguments, or tool return
values. When `include_content` is `true`, the instrumentation MAY record that
content on spans.

#### Scenario: Content attributes are absent by default
- **WHEN** tracing is enabled with default `include_content: false` and an agent
  run exchanges prompts, answers, and tool arguments
- **THEN** exported spans contain timing and metadata attributes but no prompt,
  completion, tool-argument, or tool-result content

#### Scenario: Content is recorded when explicitly enabled
- **WHEN** tracing is enabled with `include_content: true`
- **THEN** exported model-request and tool spans may include the exchanged
  content

### Requirement: Best-effort trace export

Trace export MUST NOT fail, slow to a request-breaking degree, or alter the
outcome of any ask, search, or ingest request. Exporter or collector failures
MUST be handled by the tracing pipeline (logged or dropped) without surfacing as
request errors.

#### Scenario: Collector unreachable does not fail requests
- **WHEN** tracing is enabled, the configured endpoint is unreachable, and an
  ask request is served
- **THEN** the request succeeds with the normal response and the export failure
  does not raise to the caller

### Requirement: Trace sampling

When `tracing.sample_ratio` is less than `1.0`, the system SHALL sample exported
traces at approximately that ratio while preserving parent-child relationships
within a sampled trace. A ratio of `1.0` MUST export every trace.

#### Scenario: Ratio of one exports all traces
- **WHEN** `sample_ratio` is `1.0` and several requests are traced
- **THEN** every request produces exported spans

#### Scenario: Reduced ratio drops some traces
- **WHEN** `sample_ratio` is less than `1.0` and many requests are traced
- **THEN** only a subset of traces are exported and each exported trace keeps its
  parent-child span structure

### Requirement: Graceful lifecycle

The process entry points SHALL initialize tracing once when enabled and flush
and shut down the tracer provider on exit. FastAPI shutdown and CLI completion
MUST flush pending spans so recently finished traces are exported.

#### Scenario: Server shutdown flushes pending spans
- **WHEN** the FastAPI server with tracing enabled shuts down after serving
  requests
- **THEN** pending spans are flushed and the tracer provider is shut down

#### Scenario: CLI invocation flushes pending spans
- **WHEN** a CLI ask, search, or ingest command completes with tracing enabled
- **THEN** pending spans are flushed before the process exits

#### Scenario: Tracing is initialized once per process
- **WHEN** multiple agents and LLM clients are constructed in one process with
  tracing enabled
- **THEN** a single tracer provider and exporter configuration is used
