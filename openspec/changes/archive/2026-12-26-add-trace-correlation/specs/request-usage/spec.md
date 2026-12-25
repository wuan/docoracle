# Spec Delta

## MODIFIED Requirements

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

## ADDED Requirements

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
