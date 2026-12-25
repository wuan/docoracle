# Spec Delta

## MODIFIED Requirements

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

## ADDED Requirements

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
