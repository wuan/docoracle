## Why

DocOracle calls paid LLM and embedding APIs on every ask, search, and ingest
request, but token counts and cost are discarded before reaching the caller and
no request history is kept. Users cannot see what a request consumed, and there
is no local record for auditing or understanding spend over time.

## What Changes

- **Per-request usage accounting**: collect token usage and best-effort USD cost
  for each request across every model call it makes (`ask`: chat turns, query
  embeddings, summarize calls; `search`: query embedding; `ingest`: embedding
  batches actually sent). Usage is collected per request, never accumulated on
  shared long-lived client/agent instances.
- **Surface usage in every response**:
  - `POST /ask`: additive `usage` field on the response.
  - `POST /search`: **BREAKING** response changes from a bare JSON array to an
    envelope `{"results": [...], "usage": {...}}`.
  - `POST /ingest`: additive `usage` field on the response.
  - CLI `ask`, `search`, and `ingest` print a usage/cost line; the web UI shows
    tokens/cost in the result metadata.
- **Record every request in SQLite**: a local SQLite database (configurable path,
  default `./data/requests.db`) stores one row per request with request kind and
  source, timing, model/backend/options metadata, token and cost columns, a usage
  breakdown JSON, status/error, and request text (question or search text — no
  generated answers or chunk text). Recording is best-effort and never fails the
  request.
- **Pricing**: compute USD cost from `genai-prices` where the model/provider is
  known; unknown pricing yields `NULL` cost, while requests that make no model
  calls have genuine zero usage/cost.

## Capabilities

### New Capabilities

- `request-usage`: per-request token/cost accounting, usage in API and CLI/UI
  surfaces, and SQLite persistence of requests and their usage.

### Modified Capabilities

<!-- None: hybrid-retrieval and incremental-ingest behavior is unchanged; usage
     is added as metadata around those flows. -->

## Impact

- **New**: `src/docoracle/core/usage.py` (usage summary/collector and pricing)
  and a SQLite request store module (e.g. `src/docoracle/core/request_store.py`).
- `src/docoracle/api/structured_llm_client.py`: report usage from chat/ask,
  embeddings (read `usage` from raw embedding responses), and streaming entry
  points into the per-request collector.
- `src/docoracle/backends/{protocol,engine,agent}.py`: include usage in the
  shared detailed result, capture agent run usage and summarize-tool calls.
- `src/docoracle/server/main.py`: add `usage` to ask/ingest responses, change
  `/search` to the results+usage envelope, record HTTP requests; UI result meta.
- `src/docoracle/cli.py`: print usage for ask/search/ingest and record CLI
  requests.
- `src/docoracle/core/config.py`: add request-log configuration (`path`, default
  `./data/requests.db`).
- `pyproject.toml`: declare `genai-prices` explicitly if imported directly.
- Tests: usage collection across engine/agent/tool/embedding paths, API response
  shapes (including breaking `/search` envelope), CLI output, SQLite schema and
  round-trip, pricing known/unknown/no-call cases, and best-effort write failure.
- Documentation: `README.md` and config examples describe usage fields, the
  `/search` response change, and the SQLite request log.
