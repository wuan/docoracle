# request-usage Specification

## Purpose

Makes per-request token consumption and best-effort USD cost observable to
callers and records every ask, search, and ingest request in a local SQLite
database.

## Requirements

### Requirement: Per-request usage accounting

Every ask, search, and ingest request SHALL collect aggregate token usage across
all model calls made while serving that request. Usage MUST be isolated per
request so concurrent requests never mix counts. Requests that make no model
calls MUST report zero tokens and zero cost.

#### Scenario: Engine ask includes chat and query embedding usage
- **WHEN** an ask request is served by the engine backend in hybrid or semantic
  mode
- **THEN** the reported usage includes both the query embedding call and the
  answer generation call

#### Scenario: Agent ask aggregates all model calls
- **WHEN** an ask request is served by the agent backend and the model performs
  retrieval tool calls, summarize calls, and multiple model turns
- **THEN** the reported usage sums all of those model and embedding calls into
  one per-request total

#### Scenario: Concurrent requests are isolated
- **WHEN** two ask requests are processed concurrently through a shared server
- **THEN** each response and stored row contains only the usage produced by
  that request

#### Scenario: Search without LLM calls reports zero usage
- **WHEN** a search request runs in BM25 mode
- **THEN** it reports zero tokens and zero cost

#### Scenario: Fully cached ingest reports zero usage
- **WHEN** an ingest request makes no embedding calls because every chunk hits
  the embedding cache
- **THEN** it reports zero tokens and zero cost

#### Scenario: Forced ingest counts embedding calls
- **WHEN** an ingest request forces re-embedding
- **THEN** the reported usage covers every embedding call actually sent

### Requirement: Usage fields in responses

Each API response SHALL include a `usage` object with input tokens, output
tokens, cache read tokens, cache write tokens, embedding tokens, request count,
tool call count, and USD cost. The cost field MUST distinguish unknown pricing
(`null`) from a genuine zero cost.

#### Scenario: Ask response includes usage
- **WHEN** `POST /ask` succeeds
- **THEN** the response contains a `usage` object with the token fields, request
  count, tool call count, and cost

#### Scenario: Ingest response includes usage
- **WHEN** `POST /ingest` succeeds
- **THEN** the response contains a `usage` object with the token fields, request
  count, tool call count, and cost

### Requirement: Search response envelope

The `POST /search` response SHALL be a JSON object containing a `results` array
holding the ranked search results and a `usage` object for the request.

#### Scenario: Search returns results and usage
- **WHEN** `POST /search` succeeds
- **THEN** the response body is `{"results": [...], "usage": {...}}` instead of
  a bare array

### Requirement: Pricing

The system SHALL compute best-effort USD cost for reported usage using known
model pricing. Pricing lookup MUST NOT fail a request; when pricing is unknown
the cost field MUST be `null`. A request with no model calls MUST report cost
zero.

#### Scenario: Known model is priced
- **WHEN** a request uses a model with known pricing
- **THEN** the reported cost is the priced USD amount

#### Scenario: Unknown model yields null cost
- **WHEN** a request uses a model or endpoint with no known pricing
- **THEN** the reported cost is `null` and the request still succeeds

#### Scenario: Pricing data is unavailable
- **WHEN** pricing cannot be computed for any reason
- **THEN** the request succeeds with `null` cost

### Requirement: Usage shown in CLI and web UI

The CLI `ask`, `search`, and `ingest` commands SHALL print a usage and cost
summary for the invocation. The web UI SHALL display token usage and cost for an
answered question alongside the existing result metadata, showing unknown cost
as unknown rather than as zero.

#### Scenario: CLI ask prints usage
- **WHEN** `docoracle ask` completes
- **THEN** its output includes token counts and cost

#### Scenario: CLI search and ingest print usage
- **WHEN** `docoracle search` or `docoracle ingest` completes
- **THEN** its output includes token counts and cost

#### Scenario: UI displays usage
- **WHEN** an ask response is rendered in the web UI
- **THEN** the result metadata shows token counts and cost or an unknown-cost
  indicator

### Requirement: SQLite request log

Every ask, search, and ingest request, from the HTTP server or the CLI, SHALL be
recorded as one row in a local SQLite database at the configured request-log
path, defaulting to `./data/requests.db`. The schema MUST be created on demand.

#### Scenario: Database and schema are created on first request
- **WHEN** a request is recorded and the configured database does not exist
- **THEN** the database and required table are created automatically

#### Scenario: Requests persist across runs
- **WHEN** requests are recorded by the CLI or server and the process exits
- **THEN** a later process opening the same database can read those rows

#### Scenario: Concurrent writers append rows
- **WHEN** the CLI and server write request rows concurrently to the same
  database
- **THEN** all rows are stored without loss or corruption

### Requirement: Stored row contents

Each stored row SHALL record the request kind, source (HTTP or CLI), UTC
timestamp, duration, backend and model metadata where applicable, retrieval mode
and options, token and cost columns, a usage breakdown, status and error
information, the request text, and a nullable OpenTelemetry `trace_id`. Stored
text MUST be limited to the request text and MUST NOT include generated answers
or retrieved chunk text.

#### Scenario: Ask row records request and usage
- **WHEN** an ask request completes
- **THEN** its row contains kind `ask`, source, timestamp, duration, backend,
  model, retrieval mode, options, token and cost data, and the question text

#### Scenario: Search row records query and usage
- **WHEN** a search request completes
- **THEN** its row contains kind `search`, source, query text, options, and
  token and cost data

#### Scenario: Ingest row records ingest metadata and usage
- **WHEN** an ingest request completes
- **THEN** its row contains kind `ingest`, source, ingest options and counts,
  and token and cost data

#### Scenario: Generated answers are not stored
- **WHEN** an ask request is recorded
- **THEN** the stored row does not contain the generated answer, reasoning,
  citations, or retrieved chunk text

#### Scenario: Successful request row stores trace id
- **WHEN** an ask, search, or ingest request is recorded while tracing is
  enabled and the request trace is sampled
- **THEN** the row contains the trace's 32-hex-character `trace_id`

#### Scenario: Failed request row stores trace id
- **WHEN** a request fails while tracing is enabled and the request trace is
  sampled
- **THEN** the error row contains the same request `trace_id` alongside its
  error status and error detail

#### Scenario: Trace id is null without a sampled trace
- **WHEN** a request is recorded while tracing is disabled or its trace is not
  sampled
- **THEN** the row's `trace_id` is `null`

### Requirement: Recording failures and errors

Recording a request MUST be best-effort and MUST NOT fail the request itself. A
request that fails after producing some usage MUST still be recorded with its
error status and the usage collected before failure.

#### Scenario: Database write failure does not fail the request
- **WHEN** recording a completed request fails because the database is
  unwritable
- **THEN** the caller still receives the normal successful response and the
  write failure is logged

#### Scenario: Failed request is recorded with partial usage
- **WHEN** an ask request fails during generation after an embedding call
  succeeded
- **THEN** a row is stored with error status, the error detail, and the usage
  collected so far

### Requirement: Request log schema upgrade

Existing request-log databases at schema version 1 SHALL upgrade in place to
schema version 2 by adding the nullable `trace_id` field without losing
existing rows. Newly created databases SHALL include the field from the start.

#### Scenario: Existing v1 database is migrated
- **WHEN** a request is recorded into a database created at schema version 1
- **THEN** the database gains the `trace_id` column, is marked version 2, and
  all previously stored rows remain readable with `trace_id` null

#### Scenario: New database includes trace field
- **WHEN** the request-log database is created on first record
- **THEN** the table includes the `trace_id` column and schema version 2

### Requirement: Request history exposes trace id

The request-history API SHALL include each row's `trace_id` in its returned
items, with `null` when no trace was recorded. The web UI History browser SHALL
display the trace id as copyable text in the row details when present.

#### Scenario: History item includes trace id
- **WHEN** a stored request row has a `trace_id` and the history endpoint lists
  it
- **THEN** the item includes that `trace_id` field

#### Scenario: History item without trace has null
- **WHEN** a stored request row has no recorded trace and the history endpoint
  lists it
- **THEN** the item includes `trace_id: null`

#### Scenario: UI displays copyable trace id
- **WHEN** a user expands the details of a history row that has a trace id
- **THEN** the History UI shows the trace id text so it can be copied
