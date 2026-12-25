# Design

## Context

See `proposal.md` for motivation.

Current relevant state:

- `src/docoracle/core/tracing.py` owns a process-wide `TracingRuntime`
  (`TracerProvider`, exporter, pydantic-ai `InstrumentationSettings`) and only
  exposes `configure_tracing`, `get_instrumentation_settings`,
  `shutdown_tracing`, and `tracing_session`.
- Tracing emits pydantic-ai spans only. There is no outer request span, so
  after a backend run returns or raises there is no active span from which to
  read a trace id, and search/cached ingest produce no spans at all.
- `RequestStore` uses SQLite `PRAGMA user_version = 1` with a `requests` table
  that has no trace identifier. `_ensure_schema` returns early when the stored
  version is already current, so adding a column requires an explicit v1 to v2
  migration.
- `GET /history` returns rows via `RequestStore.list_requests` and the History
  UI renders details from the returned item fields.
- Server and CLI logging use `logging.basicConfig` with a fixed format; no log
  record carries OpenTelemetry request context.
- FastAPI custom exception handlers log after the route handler has unwound.
  For unhandled `Exception` the handler is invoked by Starlette's outer
  `ServerErrorMiddleware`, outside any middleware exit context.

## Goals / Non-Goals

**Goals:**

- Give every recorded ask/search/ingest request one sampled trace id when
  tracing is enabled, for success and error outcomes.
- Persist that id on the request-log row, expose it through `/history` and the
  History UI, and include trace/span ids in application log lines.
- Migrate existing request-log databases without losing data.
- Keep disabled tracing a no-op: no span, no log context, `trace_id` null.

**Non-Goals:**

- Tempo/collector query URLs or clickable trace links in the UI; a copyable
  trace id is sufficient.
- Tracing `/health`, `/info`, `/history`, or non-recorded HTTP traffic.
- Changing the OTLP transport, exporter configuration, sampling policy, or
  `include_content` defaults.
- Storing prompts, answers, tool arguments, or other content in the request log
  or log lines.

## Decisions

### Request-level span owned by the tracing module

Add a context manager in `core/tracing.py` (for example
`request_trace(kind, source)`) that, when tracing is enabled, starts an
OpenTelemetry span around the request operation and exposes its identifiers.
When tracing is disabled or the span is not recording (sampled out), it yields
no trace id and does not construct a provider/exporter.

- Span attributes carry request kind and source as metadata; no request content
  is recorded unless `include_content` is enabled.
- Exceptions leaving the span mark it `ERROR`. Exception details follow the
  `include_content` privacy rule: with content off only the exception type is
  recorded, matching pydantic-ai instrumentation.
- The trace id is formatted as 32 lowercase hex characters from the span
  context; a span id is formatted as 16 lowercase hex characters.
- All pydantic-ai agent/model/tool spans naturally become descendants of this
  span via the active OpenTelemetry context; requests with no model calls still
  emit the request span.

*Alternatives considered:* reading the trace id from pydantic-ai's agent run
result — unavailable on errors, absent for engine/search/ingest, and misses
error paths; creating a full FastAPI middleware span for every request —
adds noise for health/history/info endpoints and still needs special handling
for outer exception handlers.

### Where the request span wraps request handling

- HTTP: `POST /ask`, `POST /search`, and `POST /ingest` open a request span
  before starting work and keep it open through success/error recording so the
  active trace id is available to `_record_success`/`_record_error`. A small
  middleware or handler-scoped context uses only these recorded endpoints.
- CLI: `ask`, `search`, and `ingest` commands wrap their operation in the same
  helper. An outer span created before `asyncio.run` in the CLI propagates into
  the coroutine context; this is verified in tests.
- For HTTP exception-handler logging, the request's trace/span ids are also
  retained on the request (for example `request.state`) while the handler runs.
  FastAPI handlers that execute after the route span unwinds read those ids so
  their log lines still correlate.

### Request-log schema v2 with in-place migration

Bump `SCHEMA_VERSION` to 2 and add nullable `trace_id TEXT` to `requests`.

- New databases are created with the column at version 2.
- Existing version-1 databases are upgraded with
  `ALTER TABLE requests ADD COLUMN trace_id TEXT` guarded by a table-info check
  so concurrent/retried migrations are safe, then `PRAGMA user_version = 2`.
  Existing rows keep all data and read back `trace_id: null`.
- `RequestStore.record` accepts `trace_id: str | None`; `list_requests` selects
  and returns `trace_id` in each `_item_from_row` result.
- No other columns change; `details_json` stays request options/counts only.

*Alternatives considered:* storing the trace id only in `details_json` avoids
a migration but makes it hard to query, filter, or display as a first-class
column; adding a separate table adds complexity for a single scalar.

### Correlation semantics

- Trace id is recorded for both `ok` and `error` rows on all three request
  kinds, whenever the request span is sampled.
- If tracing is disabled or the trace is sampled out, `trace_id` is `null`
  rather than an id that cannot be looked up in the collector.
- The single request span is the root of the request's trace. Model/tool spans
  emitted by pydantic-ai and direct structured calls inherit its trace id.
- `/history` items include the nullable `trace_id`; the History UI renders it
  as copyable text in expanded row details when present (and omits or shows a
  dash when null). No trace URL configuration is added.

### Application log trace context

Add trace-context support in `core/tracing.py` for server and CLI logging:

- When our tracing runtime is active and a valid span is current, log records
  receive the active trace id and span id. When tracing is disabled or no span
  is active, no identifier is attached and the disabled-mode log output stays
  unchanged.
- The server and CLI log formatters include the trace context when present. A
  logging filter/record attribute (rather than a custom logger wrapper at every
  call site) is used so existing `logger.*` calls get correlation for free.
- FastAPI exception handlers that run after the route span exits read retained
  per-request ids and pass them through the same log-record mechanism.

*Alternatives considered:* setting a global `LogRecordFactory` unconditionally
— works but has process-wide side effects and complicates test isolation;
explicit `extra=` on every log call — repetitive and easy to miss, though
exception handlers use an explicit override for their post-span case.

## Risks / Trade-offs

- **Sampling hides link targets** -> Only store/display trace id when the root
  span is recording; rows with sampled-out traces stay `trace_id: null`.
- **Existing database migration failure/lock** -> Run the column check and
  `ALTER TABLE` inside the existing short-lived WAL connection with busy
  timeout; record failures remain best-effort and never fail requests.
- **Request span changes trace shape** -> Agent/model spans now nest under a
  request span instead of being root; existing trace tests asserting parentage
  of agent spans may need updating, but this is the intended grouping.
- **Log volume/length** -> Adding two short ids per line is small; ids are
  omitted when absent to avoid noise in disabled mode.
- **Exception handlers outside span scope** -> Retain ids on request state for
  handlers that log after route unwind, and test both handled
  (`AgentLimitError`) and unhandled exception logging paths.
- **Content leakage in error spans/logs** -> Trace spans obey `include_content`
  (type-only exceptions when off); log lines carry ids only, not request
  content beyond existing messages. Existing request-log privacy limits remain.

## Migration Plan

1. Extend `core/tracing.py` with request-span and active-trace-context helpers,
   plus log correlation support.
2. Update `RequestStore` to schema v2 with `trace_id`, migration, record/list
   support; add migration tests with a pre-created v1 database.
3. Wrap server ask/search/ingest and CLI ask/search/ingest operations in
   request spans and pass trace ids to request-log recording.
4. Expose `trace_id` through `/history` and the History UI; update
   `README.md`.
5. Wire trace context into server/CLI log formatting, including FastAPI
   exception-handler logging.

Rollback: disable tracing (`tracing.enabled: false`) to return to null trace
ids; existing v2 databases remain readable by v2-aware code. Reverting schema
code would require keeping the added column or dropping it manually; no
migration data loss is expected.
