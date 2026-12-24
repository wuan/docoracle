# query-history Specification

## Purpose

Lets users browse recorded ask, search, and ingest requests from the local
SQLite request log in the web UI, with filters, usage metadata, and re-running
past ask questions.

## Requirements

### Requirement: History listing endpoint

The server SHALL expose a read-only `GET /history` endpoint returning recorded
requests ordered newest first, with each item including its identifier,
timestamp, kind, source, status, error, duration, request text, backend, model,
retrieval mode, token counts, cost, tool calls, and stored details.

#### Scenario: History returns recorded requests newest first
- **WHEN** a client calls `GET /history` and the request log contains rows
- **THEN** the response is a JSON object with an `items` array ordered newest
  first and a `total` count of matching rows

#### Scenario: History row carries usage and metadata
- **WHEN** an ask request row is returned by `GET /history`
- **THEN** the item includes kind `ask`, source, status, timestamp, request
  text, duration, backend, model, retrieval mode, token counts, tool calls,
  and cost

#### Scenario: Unknown cost stays null
- **WHEN** a recorded request has no known pricing
- **THEN** the history item has `cost_usd` as `null` rather than `0`

### Requirement: History filters

`GET /history` SHALL support optional filters by `kind`, `source`, `status`,
and case-insensitive request-text substring search via `q`, and MUST reject
unsupported filter values with a validation error.

#### Scenario: Filter by kind
- **WHEN** a client requests `GET /history?kind=search`
- **THEN** only rows with kind `search` are returned

#### Scenario: Filter by source and status
- **WHEN** a client requests `GET /history?source=cli&status=error`
- **THEN** only CLI rows with error status are returned

#### Scenario: Filter by request text
- **WHEN** a client requests `GET /history?q=urlaub`
- **THEN** only rows whose request text contains `urlaub` ignoring case are
  returned

#### Scenario: Invalid filter value
- **WHEN** a client requests an unsupported `kind`, `source`, or `status`
- **THEN** the server responds with a 422 validation error

### Requirement: History pagination

`GET /history` SHALL support `limit` and `offset` parameters with a default
limit and a maximum cap, and MUST report the total number of matching rows
independently of the returned page.

#### Scenario: Limit and offset page through results
- **WHEN** a client requests `GET /history?limit=10&offset=10` and 25 rows match
- **THEN** the response returns items 11 through 20 and `total` is 25

#### Scenario: Limit is capped
- **WHEN** a client requests a `limit` above the maximum cap
- **THEN** the server returns at most the capped number of items

#### Scenario: Invalid pagination values
- **WHEN** a client requests a non-positive `limit` or a negative `offset`
- **THEN** the server responds with a 422 validation error

### Requirement: Missing history database

`GET /history` MUST treat a missing request-log database as empty history and
MUST NOT create the database file or schema.

#### Scenario: Database does not exist
- **WHEN** a client calls `GET /history` and the configured database file does
  not exist
- **THEN** the response is `{"items": [], "total": 0}` and no database file is
  created

### Requirement: History exposes stored request data only

History responses and the UI MUST use only data already recorded in the request
log and MUST NOT include generated answers, reasoning, citations, or retrieved
chunk text.

#### Scenario: Ask history item has no answer content
- **WHEN** an ask request is returned by `GET /history`
- **THEN** the item contains the stored request metadata and question text but
  no generated answer, reasoning, citations, or chunk text

### Requirement: Web UI history browser

The web UI SHALL replace the localStorage recent-questions list with a
server-backed History view that lists recorded requests and lets users filter
by kind and search request text, load more results, and expand a row to inspect
its metadata and error details.

#### Scenario: History rows are displayed
- **WHEN** a user opens the web UI and the server has recorded requests
- **THEN** the History view shows rows with timestamp, kind, source, status,
  request text, duration, and token/cost usage, showing unknown cost as unknown

#### Scenario: History view is hidden when empty
- **WHEN** the request log is missing or has no requests
- **THEN** the History view shows no rows and does not render an error

#### Scenario: Filtering in the UI
- **WHEN** a user selects a kind filter or enters a text search in the History
  view
- **THEN** the view requests matching rows from `GET /history` and updates the
  list

#### Scenario: Expanding a row
- **WHEN** a user expands a history row
- **THEN** details such as backend, model, retrieval mode, tool calls, stored
  details, or error text are shown

#### Scenario: Local question history is no longer used
- **WHEN** a user asks a question in the web UI
- **THEN** no question history is written to or read from browser localStorage

### Requirement: Re-run ask from history

Clicking an `ask` history row in the web UI SHALL prefill the question input
and submit it through the ask flow, while clicking a `search` row SHALL only
prefill the question input.

#### Scenario: Re-run an ask query
- **WHEN** a user clicks an `ask` row in the History view
- **THEN** the question input is filled with that row's request text and the
  ask request is submitted

#### Scenario: Prefill a search query
- **WHEN** a user clicks a `search` row in the History view
- **THEN** the question input is filled with that row's request text and no
  ask request is submitted automatically
