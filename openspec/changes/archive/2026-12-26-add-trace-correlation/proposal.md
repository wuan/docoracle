# Proposal

## Why

The SQLite request log and application logs record every ask, search, and ingest
request, including failures such as an agent exceeding its tool-call limit, but
they carry no identifier that ties a row or log line to the exported
OpenTelemetry trace for that request. Correlating a failed request in Tempo
with its request-log row and server/CLI logs currently requires manual
timestamp matching.

## What Changes

- Emit a request-level OpenTelemetry span around each recorded ask, search, and
  ingest operation when tracing is enabled, so all model and tool spans of a
  request share one trace and every request (including errors and requests with
  no model calls) has a trace id.
- Add a nullable `trace_id` column to the SQLite request log and migrate
  existing v1 databases in place. Store the sampled request trace id on both
  successful and error rows; leave it `null` when tracing is disabled or the
  trace is not sampled.
- Return `trace_id` in `GET /history` items and show it as copyable text in the
  History UI expanded row details.
- Include the active OpenTelemetry trace id and span id on Python log records
  so server and CLI log lines correlate with the same trace.
- Keep disabled tracing a no-op: no provider, no request span, and `null`
  trace ids.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `request-usage`: stored request-log rows gain a nullable `trace_id` field,
  databases upgrade from schema v1 to v2, and `/history` returns the field.
- `otel-tracing`: request-level spans cover recorded requests, log records carry
  trace/span context, and trace ids are available to request-log recording
  without changing the disabled no-op behavior.

## Impact

- `src/docoracle/core/request_store.py`: add `trace_id` column, schema v2
  migration, record/list support.
- `src/docoracle/core/tracing.py`: request span context helper and active log
  trace-context access.
- `src/docoracle/server/main.py`: wrap request operations in request spans,
  record trace ids, inject trace context into log records/format.
- `src/docoracle/server/static/ui.html`: render copyable trace id in history
  row details.
- `src/docoracle/cli.py`: wrap CLI operations in request spans, record trace
  ids, and configure log trace context.
- `README.md`: document trace correlation in request history and tracing
  sections.
- Tests: request-store migration and fields, history API/UI exposure, tracing
  request spans with sampled/unsampled/disabled cases, and log trace-context
  injection. No new dependencies.
