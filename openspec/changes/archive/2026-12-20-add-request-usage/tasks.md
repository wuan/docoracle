# Tasks

## 1. Usage primitives and configuration

- [x] 1.1 Add `src/docoracle/core/usage.py` with `UsageSummary`, breakdown
  entries, a per-request `UsageCollector`, and a best-effort price helper
  (`Decimal` in-process, nullable on unknown pricing); declare `genai-prices`
  explicitly in `pyproject.toml`; verify with unit tests for aggregation, known
  pricing, unknown pricing returning `None`, and zero-call requests reporting
  zero tokens and zero cost.
- [x] 1.2 Add `request_log.path` configuration (default `./data/requests.db`);
  verify with config tests for default path and YAML override, and document the
  new setting in `README.md`.

## 2. Usage capture in client and backends

- [x] 2.1 Extend `StructuredLLMClient` (`ask`, `ask_async`, `chat`,
  `chat_async`, `embed`, `embed_batch`, streaming helpers) to accept an optional
  usage collector, record tokens/cost for each call, and parse embedding
  responses' `usage` defensively; verify with tests for structured/chat calls,
  embedding usage present/absent, breakdown phases, and streaming final usage
  when a collector is provided.
- [x] 2.2 Include a `usage` entry in the shared detailed result
  (`build_answer_result`) and populate it from `QAEngine` (query embedding +
  answer generation); verify with engine tests covering hybrid/semantic ask
  totals and BM25 zero usage.
- [x] 2.3 Add per-run usage collection to `QAAgent`: store the collector on
  `RetrievalState` for retrieval-tool embeddings, give `SummaryTool` access via
  `RunContext`, merge agent-run usage into the collector, and expose it on the
  detailed result; verify with agent tests for multi-turn tool calls, summarize
  calls, and concurrent runs not mixing usage.
- [x] 2.4 Add an optional usage collector to `AnswerBackend.get_related_chunks`
  in the protocol, engine, and agent; verify with tests that query embedding
  usage is reported for hybrid/semantic and zero for BM25.

## 3. SQLite request store

- [x] 3.1 Implement `src/docoracle/core/request_store.py` using stdlib
  `sqlite3`: lazy database/schema creation (`PRAGMA user_version`), WAL mode and
  busy timeout, insert of one row per request with all usage/detail/text
  columns; verify with tests for schema creation, persistence across store
  instances, stored field values for each kind, and absence of generated answer
  or chunk text.
- [x] 3.2 Make recording best-effort: catch/log write errors without failing the
  caller, and support recording error rows with status/error and partial usage;
  verify with tests for an unwritable database path and a failed request row.
- [x] 3.3 Verify concurrent writers append rows without loss or corruption
  (threads/processes writing to the same database) in a test.

## 4. HTTP API and server recording

- [x] 4.1 Add `UsageInfo` response models and wire them into the API: additive
  `usage` on `POST /ask` and `POST /ingest`, and the breaking `/search` envelope
  `{"results": [...], "usage": {...}}`; update server tests (including existing
  `/search` assertions) and `README.md` API documentation.
- [x] 4.2 Record every HTTP request (`/ask`, `/search`, `/ingest`) with
  `kind`, `source="http"`, duration, options/details, request text, usage, and
  error status when applicable; verify with server tests covering successful
  rows for each endpoint and an error row with partial usage.

## 5. CLI and web UI

- [x] 5.1 Print a usage/cost summary for CLI `ask`, `search`, and `ingest`
  (showing unknown cost distinctly from zero) and record CLI requests with
  `source="cli"`; verify with CLI tests for output and stored rows, and update
  `README.md` command documentation.
- [x] 5.2 Render token usage and cost in the web UI result metadata, displaying
  unknown cost as unknown; verify with a server/UI test asserting the markup
  handles present, null, and missing usage, and update the UI feature notes in
  `README.md`.

## 6. Integration verification

- [x] 6.1 Run the full test suite (`pytest`), lint (`ruff check`), format check
  (`ruff format --check`), and strict type check (`basedpyright`) and confirm
  all pass.
- [x] 6.2 Exercise an end-to-end mocked ask/search/ingest flow through both
  server and CLI against the same temporary database and verify returned usage,
  CLI/UI output, and queried SQLite rows agree.

## Workflow follow-up

- Archive the change after the project's review requirements are satisfied.
