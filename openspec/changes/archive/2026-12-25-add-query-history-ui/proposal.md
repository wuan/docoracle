# Proposal

## Why

The request log already records every ask, search, and ingest request from both
the HTTP server and the CLI in SQLite, but there is no way to read it back.
The web UI only keeps the last 10 ask questions in browser `localStorage`, so
history is lost across browsers and misses CLI and search activity. Users need
to browse past queries and their usage metadata in one place.

## What Changes

- Add a read path to the SQLite request store for listing recorded requests
  with optional filters and pagination. Reads are read-only and never create
  the database or schema.
- Add `GET /history` on the server to expose recorded requests with filters
  (`kind`, `source`, `status`, text search) and `limit`/`offset` pagination.
- Replace the web UI's localStorage "Recent Questions" card with a History
  browser backed by `/history`: list rows show timestamp, kind, source, status,
  request text, duration, and token/cost usage; expanded rows show metadata
  such as backend/model/mode, tool calls, details, and error text.
- Clicking an `ask` history row prefills and resubmits the question via
  `/ask`. Search rows only prefill the question box (the UI has no search
  mode).
- Remove the localStorage question history so there is a single history view.
- No change to stored request data: generated answers, reasoning, citations,
  and retrieved chunk text remain unrecorded.

## Capabilities

### New Capabilities

- `query-history`: Read-only browsing of recorded ask, search, and ingest
  requests through an HTTP endpoint and the web UI, including filtering,
  pagination, usage metadata, and re-running ask queries.

### Modified Capabilities

- None.

## Impact

- `src/docoracle/core/request_store.py`: new read/list method.
- `src/docoracle/server/main.py`: new `GET /history` endpoint.
- `src/docoracle/server/static/ui.html`: replace localStorage history with the
  server-backed History view.
- Tests for the request store read method, the endpoint, and UI behavior where
  practical.
- `request-usage` storage guarantees remain unchanged. The endpoint exposes
  request text and metadata with the same unauthenticated access model as the
  existing API, accepted because the application runs only on a private
  family network.
