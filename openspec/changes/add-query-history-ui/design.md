# Design

## Context

See proposal.md - Why. Relevant current state:

- `RequestStore` (`src/docoracle/core/request_store.py`) creates the SQLite
  schema lazily on the first `record()` call and has no read method. Each write
  uses a short-lived connection.
- The `requests` table stores `created_at`, `kind`, `source`, `status`,
  `error`, `duration_ms`, `backend`, `model`, `retrieval_mode`,
  `request_text`, token columns, `cost_usd`, `usage_json`, and `details_json`.
  Indexes exist on `created_at` and `kind`.
- The server (`src/docoracle/server/main.py`) already reads the request-log
  path from `config.request_log.path` when recording. The UI
  (`src/docoracle/server/static/ui.html`) is a single vanilla HTML/JS page and
  keeps up to 10 ask questions in `localStorage` under `qaHistory`.

## Goals / Non-Goals

**Goals:**
- Add a minimal read API over the existing request log without changing the
  write path or schema.
- Keep reads safe when the database is absent or empty.
- Surface history uniformly for CLI and HTTP requests in the existing UI.

**Non-Goals:**
- Storing or displaying generated answers, reasoning, citations, or chunks.
- Authentication, access control, retention, deletion, or export.
- A search-mode UI or a CLI history command.

## Decisions

- **Data source: SQLite request log.** Captures CLI and HTTP ask/search/ingest
  traffic in one place. Alternative rejected: extending `localStorage`, which
  is per-browser and misses CLI activity.
- **Read-only connection with `sqlite3` URI `mode=ro`.** A missing database
  fails at open time and is mapped to empty results, so reads never create the
  file or schema. This avoids racing with concurrent writers and side effects
  on a GET. `details_json` and `usage_json` are parsed defensively, defaulting
  to `{}` and `[]` on malformed data.
- **`RequestStore.list_requests(...)` method.** Takes optional `kind`,
  `source`, `status`, `q`, `limit`, `offset` and returns `(items, total)`.
  Filtering uses parameterized SQL; `q` uses a `LIKE` substring match with
  escaped wildcards, case-insensitive via `LOWER`. Ordering is
  `created_at DESC, id DESC`. `total` comes from a matching `COUNT(*)`.
- **Endpoint contract.** `GET /history` validates `kind`/`source`/`status`
  against the known sets (`ask`, `search`, `ingest`; `http`, `cli`; `ok`,
  `error`) and returns 422 for invalid values, matching the existing
  retrieval-mode validation style. `limit` defaults to 50 and is capped at
  200; `offset` defaults to 0 and must be non-negative. Returns
  `{"items": [...], "total": n}`.
- **UI integration.** Replace the `Recent Questions` card with a `History`
  card inside the existing single-file UI. The card loads `/history` on page
  load, has kind filter buttons (All/Ask/Search/Ingest), a debounced text
  search, and a "Load more" button using offset pagination. Rows are rendered
  with `escapeHtml` as the existing UI does. Expanding a row toggles a details
  block rendered from the item. Remove all `qaHistory` localStorage
  reads/writes.
- **Re-run behavior.** `ask` rows trigger the existing ask form submit after
  prefilling the input. `search` rows only fill the input because the UI has
  no `/search` interaction today.
- **No authentication on `/history`.** The endpoint stays open, matching the
  rest of the API and reflecting the deployment model: DocOracle runs only on a
  private family network. Adding auth is deferred until that deployment model
  changes.

## Risks / Trade-offs

- [Unauthenticated exposure] The server binds `0.0.0.0` by default with CORS
  `*`, so `GET /history` exposes request text from CLI and HTTP to anyone who
  can reach the server. → Accepted for now: the application runs only on a
  private family network, the same access model as existing endpoints. If it
  is ever exposed beyond that network, add authentication before exposing
  `/history`. Users should still avoid putting secrets in queries.
- [Large request log] Unbounded database growth can make counting/filtering
  slower. → Pagination with a capped limit keeps responses bounded; existing
  indexes cover ordering and kind filters. Retention is out of scope.
- [Read failure] A corrupt or locked database could fail history reads. →
  The endpoint may surface a server error; it must not affect ask/search/ingest
  recording, which remains best-effort and separate.
- [UI error state] A history fetch failure should not break ask functionality.
  → Handle fetch errors locally in the History card, leaving the ask form
  usable.

## Migration Plan

Additive only: no schema change, no data migration, no config change. Deploy by
restarting the server to pick up the new endpoint and UI. Rollback is reverting
the server, UI, and request-store changes; existing request-log data remains
valid.
