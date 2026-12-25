# Tasks

## 1. Tracing request spans and log context

- [x] 1.1 Add a request-level span helper in `core/tracing.py` that is a no-op when tracing is disabled, returns no trace id when the span is not recording, formats sampled trace/span ids as lowercase hex, and marks errors while respecting `include_content`; verify with unit tests for enabled, disabled, sampled-out, and error cases.
- [x] 1.2 Add log trace-context support in `core/tracing.py` and wire server/CLI log formatting so active trace/span ids appear on log lines only while our tracing runtime/span is active; verify with logging tests that enabled traced logs include ids and disabled/no-span logs are unchanged.
- [x] 1.3 Expose retained request trace/span ids for FastAPI exception handlers that log after the route span unwinds; verify tests cover `AgentLimitError` and unhandled exception log lines carrying the request trace id.

## 2. Request log schema v2

- [x] 2.1 Add nullable `trace_id` to `RequestStore` schema version 2 with an idempotent v1→v2 `ALTER TABLE` migration that preserves existing rows; verify with tests creating a v1 database then recording/listing rows and confirming version 2, preserved data, and null trace ids.
- [x] 2.2 Accept `trace_id` in `RequestStore.record` and include it in `list_requests` items for both success and error rows; verify with request-store tests for stored trace id, null default, and returned history items.
- [x] 2.3 Update `README.md` Request Log/History sections to document `trace_id`, schema version 2, and copyable trace correlation; verify documented fields match the implemented record/history output.

## 3. Wire server, CLI, and History UI

- [x] 3.1 Wrap HTTP `POST /ask`, `POST /search`, and `POST /ingest` in request spans and pass the sampled trace id into success/error recording; verify server tests cover success, `AgentLimitError`, model-less search/cached ingest, disabled tracing, and sampled-out trace ids.
- [x] 3.2 Wrap CLI `ask`, `search`, and `ingest` in request spans and pass trace ids into request-log rows; verify CLI tests cover async ask trace propagation, search/ingest, errors, and disabled tracing.
- [x] 3.3 Return `trace_id` from `GET /history` and render it as copyable text in History UI expanded details when present; verify API and UI tests for present and null trace ids.
- [x] 3.4 Update `README.md` tracing and history/UI documentation for request-level spans, log trace context, and trace id display; verify examples and field lists match behavior.

## 4. Integration verification

- [x] 4.1 Run the full test suite and `openspec validate add-trace-correlation --strict`; confirm all tests pass and the change validates.
