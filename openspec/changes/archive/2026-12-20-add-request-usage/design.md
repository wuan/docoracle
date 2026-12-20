# Design

## Context

See `proposal.md` for motivation and `specs/request-usage/spec.md` for the
behavior contract. The current code shape that constrains the design:

- `QAAgent` and `StructuredLLMClient` are long-lived singletons in the HTTP
  server (`src/docoracle/server/main.py`) and shared across concurrent requests.
  Any usage counter stored on them would mix requests.
- `StructuredLLMClient` already uses pydantic-ai for chat, structured answers,
  and streaming. pydantic-ai 2.54 exposes usage on `ModelResponse.usage`,
  `AgentRunResult.usage`, and `StreamedResponse.usage` (`input_tokens`,
  `output_tokens`, `cache_read_tokens`, `cache_write_tokens`, `requests`,
  `tool_calls`, `cost`). Agent runs fill `cost` through `genai-prices`; direct
  model calls return token counts but not filled cost.
- Embeddings bypass pydantic-ai and call the OpenAI-compatible `/embeddings`
  endpoint with `requests`, where `response.json()["usage"]` carries prompt/total
  tokens when the provider supplies it.
- The agent can make multiple model turns per request; `SummaryTool` calls
  `llm_client.chat` outside the agent run; retrieval tool calls make query
  embedding calls. These must all roll into one request total.
- `build_answer_result` in `src/docoracle/backends/protocol.py` is the single
  detailed-result contract shared by both backends.
- The vector store uses files in `vector_store.path`; the UI has no server-side
  history (recent questions are browser `localStorage`). SQLite is a new local
  store.

## Goals / Non-Goals

**Goals:**

- One consistent per-request usage object across engine and agent backends and
  across ask/search/ingest entry points.
- Safe collection under concurrent requests and with a long-lived shared agent.
- Best-effort pricing that never blocks or fails a request.
- Simple, dependency-free SQLite persistence (stdlib `sqlite3`) usable from both
  CLI and server against the same file.

**Non-Goals:**

- Manual per-model price override configuration.
- Streaming usage reporting through CLI/server (streaming helpers are currently
  unused by entry points; they may record usage into a collector if passed).
- Querying/viewing the request log (read endpoint, UI history, dashboards).
- Tracking token use inside third-party MCP tool servers.
- Database retention/pruning policies.

## Decisions

### Explicit per-request usage collector, not shared counters or contextvars

Introduce a `UsageCollector` (in `src/docoracle/core/usage.py`) holding an
aggregate `UsageSummary` plus a list of per-call breakdown entries and an
`add_usage(...)` API. Each ask/search/ingest call creates its own collector and
passes it down explicitly:

- `StructuredLLMClient` methods accept an optional collector (`ask`,
  `ask_async`, `chat`, `chat_async`, `embed`, `embed_batch`, streaming helpers).
  When a collector is supplied, each call records tokens/cost/phase.
- `QAEngine` creates a collector in `_retrieve`/`_generate_answer` and passes it
  to embedding and answer calls.
- `QAAgent` stores the collector on the per-run `RetrievalState` dependency so
  `RetrievalTool` embeddings and `SummaryTool` (`RunContext[RetrievalState]`)
  record into it; `_run`/`_run_async` then merge the agent run's aggregated
  `result.usage` into the same collector. `QAAgent` gains no mutable shared
  usage state.
- Entry-point code (CLI/server) creates the collector around `ingest` via the
  `embed_fn` closure, and around search/ask calls.

*Alternatives considered:*
- **contextvars** — rejected as the primary mechanism: pydantic-ai sync paths
  (`run_sync`, `model_request_sync`) run event loops in worker threads, and
  relying on context propagation through tools/threads is fragile.
- **Counters on `StructuredLLMClient`/`QAAgent`** — rejected; shared across
  concurrent requests in the server.
- **Returning `(result, usage)` from every client method** — invasive and
  forces callers to merge manually; an optional collector preserves existing
  call signatures and tests.

### Usage shape and pricing

`UsageSummary` exposes `input_tokens`, `output_tokens`, `cache_read_tokens`,
`cache_write_tokens`, `embedding_tokens`, `requests_count`, `tool_calls`, and
`cost_usd: Decimal | None`. Breakdown entries carry `phase` (`chat`, `agent`,
`summarize`, `embedding`), `model`, token fields, and `cost_usd`.

- Agent-run usage comes from `AgentRunResult.usage` (already priced by
  pydantic-ai); add it as one `agent` breakdown entry.
- Direct model calls (`chat`/`summarize`, structured `ask` if cost is unfilled,
  streaming) and embeddings are priced with `genai-prices`
  (`calc_price(..., model_ref=model, provider_api_url=llm.api_url)`), catching
  lookup/value errors and yielding `None`. Add `genai-prices` as an explicit
  project dependency.
- Embedding tokens are parsed from the embedding response's `usage`
  (`prompt_tokens`/`input_tokens`, fallback `total_tokens`, else unknown/zero);
  absent usage yields zero tokens and `None` cost.
- A request with no model calls has all-zero tokens, `requests_count = 0`, and
  `cost_usd = 0` (genuine zero), distinct from `None` (unknown pricing).
- Cost is kept as `Decimal` in-process, converted to float for JSON responses
  and stored in SQLite as `REAL` (nullable).

### API and output contracts

- `AskResponse.usage` and `IngestResponse.usage` are additive
  `UsageInfo` objects.
- `POST /search` changes to `SearchResponse { results: list[SearchResult], usage:
  UsageInfo }` (**BREAKING**, agreed). `get_related_chunks` gains an optional
  collector parameter so the handler can populate usage without changing its
  return type.
- CLI `ask`, `search`, `ingest` print a usage line (tokens and cost, with
  `cost: unknown` when `None`).
- UI renders token count and cost in the existing `resultMeta` block per answer
  (no per-browser cost history).

### SQLite request store

New `src/docoracle/core/request_store.py` using stdlib `sqlite3`.

Config:

```yaml
request_log:
  path: ./data/requests.db
```

Schema created lazily on first record with `PRAGMA user_version = 1`:

```sql
CREATE TABLE IF NOT EXISTS requests (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,          -- UTC ISO-8601
  kind TEXT NOT NULL,                -- ask | search | ingest
  source TEXT NOT NULL,              -- http | cli
  status TEXT NOT NULL,              -- ok | error
  error TEXT,
  duration_ms REAL,
  backend TEXT,
  model TEXT,
  retrieval_mode TEXT,
  request_text TEXT,                 -- question / search text; NULL for ingest
  input_tokens INTEGER NOT NULL DEFAULT 0,
  output_tokens INTEGER NOT NULL DEFAULT 0,
  cache_read_tokens INTEGER NOT NULL DEFAULT 0,
  cache_write_tokens INTEGER NOT NULL DEFAULT 0,
  embedding_tokens INTEGER NOT NULL DEFAULT 0,
  requests_count INTEGER NOT NULL DEFAULT 0,
  tool_calls INTEGER NOT NULL DEFAULT 0,
  cost_usd REAL,                     -- NULL when unknown
  usage_json TEXT NOT NULL DEFAULT '[]',   -- per-call breakdown
  details_json TEXT NOT NULL DEFAULT '{}'  -- kind-specific options/counts
);
CREATE INDEX IF NOT EXISTS idx_requests_created_at ON requests(created_at);
CREATE INDEX IF NOT EXISTS idx_requests_kind ON requests(kind);
```

- Connection handling: open a short-lived connection per write, set
  `PRAGMA journal_mode=WAL` and `busy_timeout=5000` on initialization, create
  parent directory if needed. No shared connection or background writer.
- `details_json` holds ask filters/k, search k/module, ingest `antora_root`,
  chunk size/overlap/force, and resulting counts (added/changed/removed/
  embedded/total_chunks). `request_text` is question for ask and text for
  search; ingest stores no free-form text beyond configured path/options.
- Recording is best-effort: wrap the insert in try/except, log a warning, and
  never alter the response. Failed requests are still recorded with `status =
  error`, error message, and collector contents at failure time.
- Server records in each handler (`/ask`, `/search`, `/ingest`) with
  `source="http"`; CLI records after each command with `source="cli"`.
  Duration measured around the backend/ingest work.

*Alternatives considered:*
- **SQLAlchemy/ORM** — unnecessary new dependency for one table.
- **JSONL log** — rejected by request; SQLite gives queryable columns.
- **One row per model call** — more granular but complicates per-request
  response and joins; aggregate row + `usage_json` breakdown captures both.

### Failure and error handling

- Database errors are logged and swallowed for recording; response path is
  untouched.
- Pricing errors are swallowed to `None`.
- If generation fails after embeddings succeed, the entry point records the
  error row using the collector's partial usage before propagating/returning the
  error as today.

## Risks / Trade-offs

- [Breaking `/search` response] → Config/tests/README updated in the same
  change; no server-side consumers exist in this repo.
- [Provider embedding responses may omit `usage` or use different keys] →
  Parse defensively; tokens default to zero and cost to `None`; never fail.
- [Pricing data may be stale or missing for newer models] → `cost` is nullable
  and documented as best-effort; overrides can be added later.
- [Double counting agent usage] → Agent aggregate comes from one source
  (`result.usage`), while tool-side collector entries only cover calls outside
  the agent run (embeddings, summarize).
- [SQLite concurrent CLI/server writes] → WAL + `busy_timeout`; a locked write
  beyond timeout logs a warning and is dropped rather than failing the request.
- [PII in stored request text] → Request text only, no answers or chunks;
  local DB file; retention/pruning left for later.
- [DB growth] → No pruning in v1; rows are compact; indexes limited to
  timestamp and kind.

## Migration Plan

- No existing request-log data to migrate; schema v1 is created on demand. A
  different database file can be configured or the feature disabled by pointing
  at an unwritable path (writes warn and are skipped) until retention controls
  exist.
- Rollback: remove `request_log` config and response `usage` fields; revert
  `/search` envelope. The SQLite file can be deleted independently.
