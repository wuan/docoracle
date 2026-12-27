[![Quality gate status](https://sonarcloud.io/api/project_badges/measure?project=wuan_docoracle&metric=alert_status)](https://sonarcloud.io/summary/new_code?id=wuan_docoracle)
[![Lines of Code](https://sonarcloud.io/api/project_badges/measure?project=wuan_docoracle&metric=ncloc)](https://sonarcloud.io/summary/new_code?id=wuan_docoracle)
[![Coverage](https://sonarcloud.io/api/project_badges/measure?project=wuan_docoracle&metric=coverage)](https://sonarcloud.io/summary/new_code?id=wuan_docoracle)
[![Duplicated Lines (%)](https://sonarcloud.io/api/project_badges/measure?project=wuan_docoracle&metric=duplicated_lines_density)](https://sonarcloud.io/summary/new_code?id=wuan_docoracle)
[![Maintainability issues](https://sonarcloud.io/api/project_badges/measure?project=wuan_docoracle&metric=software_quality_maintainability_issues)](https://sonarcloud.io/summary/new_code?id=wuan_docoracle)
[![Reliability issues](https://sonarcloud.io/api/project_badges/measure?project=wuan_docoracle&metric=software_quality_reliability_issues)](https://sonarcloud.io/summary/new_code?id=wuan_docoracle)

# DocOracle

Answer questions about your Antora/AsciiDoc documentation using LLM APIs.

## Requirements

- **Python 3.12 or higher** (Pydantic v2 and pydantic-ai require Python 3.10+)
- New dependencies: `pydantic>=2.5.0`, `pydantic-ai>=2.0.0`

## Features

- **Antora-aware**: Leverages Antora's directory structure and metadata
- **Configurable chunking**: Split documents into embeddable chunks with configurable size
- **Local hybrid store**: FAISS vectors + BM25 index stored locally
- **Hybrid retrieval**: Semantic similarity fused with BM25 lexical search via Reciprocal Rank Fusion (RRF) by default; semantic-only and BM25-only modes are also available
- **German-aware BM25**: Snowball German stemmer and stopword filtering tuned for the German documentation corpus
- **Retrieval provenance**: Every retrieved chunk records which retriever(s) found it
- **Source linking**: Citations use compact human-readable labels (e.g. `IT > Medien #fotografie`), and the web UI renders resolved citations as clickable links to the published Antora page when `antora_site.url` is configured
- **Filtering**: Search within specific modules, components, or versions
- **Structured outputs**: Type-safe LLM responses with Pydantic validation
- **Per-request usage accounting**: Token counts and best-effort USD cost for ask, search, and ingest requests, surfaced in API responses, CLI output, and the web UI
- **Local request log**: Every ask, search, and ingest request (HTTP or CLI) is recorded in SQLite (`./data/requests.db` by default) with usage, timing, and request metadata (no generated answers or chunk text)
- **Automatic store reload**: A running server detects store updates written by an external ingest and reloads without a restart (store data only; config and open browser tabs are not refreshed)

## Quick Start

### 1. Install dependencies

```bash
pip install -e .
```

### 2. Configure

Create a `config.yaml` file (or use the provided one):

```yaml
embedding:
  model: mistral-embed
  api_key: ${LLM_API_KEY}
  chunk_size: 512
  chunk_overlap: 50

vector_store:
  type: faiss
  path: ./data/vectorstore

request_log:
  path: ./data/requests.db  # Local SQLite request log

sources:
  antora_root: ./antora-docs  # Path to your Antora project
  # disabled_sources:         # Playbook repository URLs to exclude
  #   - https://git.example.com/doc/example-repo
```

Set your LLM API key. You can either:

**Option 1: Environment variable**
```bash
export LLM_API_KEY="your-api-key-here"
```

**Option 2: .env file**
```bash
# Create .env file
cp .env.example .env
# Edit .env and add your API key
LLM_API_KEY=your_api_key_here
```

The application automatically loads environment variables from a `.env` file if present, searching upward from the working directory and also checking the directory containing the selected config file. `docoracle --config <path> serve` starts the server with that config file.

### 3. Prepare your Antora project

Ensure your Antora project has this structure:

```
antora-docs/
├── antora.yml          # Component configuration
└── modules/
    └── module-name/
        ├── pages/
        │   └── page.adoc
        └── nav.adoc     # Navigation (optional)
```

### 4. Ingest documentation

```bash
# Using CLI
python -m docoracle.cli ingest
docoracle ingest

# With options
docoracle ingest --antora-root ./docs --chunk-size 256 --overlap 25
```

This will:
1. Load all AsciiDoc files from your Antora project
2. Parse metadata (module, component, version, page role)
3. Split into chunks (512 tokens by default)
4. Reconcile chunks with the existing store by deterministic chunk ID, keeping
   unchanged chunks, replacing changed ones, and deleting removed ones for the
   components loaded in this run
5. Reuse cached embeddings for unchanged text and generate embeddings only for
   new or changed chunks (unless `--force` is given)
6. Update the local FAISS semantic index, BM25 lexical index, embedding cache,
   and store version marker

> **Note**: Re-ingest is required after upgrading from a pre-`0.2.0` install — the on-disk layout changed from `metadata.pkl` to `chunks.pkl` + `bm25.pkl` + `index.faiss` (plus `_id_map.pkl`, `embedding_cache.pkl`, and `store_version.json`). See [On-disk layout](#on-disk-layout) below.

### 5. Start the web server

```bash
# Using CLI
docoracle serve
docoracle serve --port 8080
docoracle serve --host 0.0.0.0  # reachable from other machines, see below
docoracle serve --reload  # restart on code changes (development)

# Or directly
python -m docoracle.cli serve
```

### 6. Ask questions via CLI

```bash
# Simple question
docoracle ask "How do I configure the database?"

# Filter by module
docoracle ask "What are the API endpoints?" --module module-api

# Show sources
docoracle ask "How to install?" --show-sources

# Show full context
docoracle ask "What's new in v2?" --show-context
```

## Using the Web Server

### Start the server

```bash
# Using the installed script
docoracle-server

# Or directly with uvicorn
python -m docoracle.server

# Or with custom host/port
uvicorn docoracle.server.main:app --host 127.0.0.1 --port 8000 --reload
```

The server will start at `http://localhost:8000` and only accept connections from
this machine. The API has no authentication, so pass `--host 0.0.0.0` only on a
trusted network.

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` or `/ui` | Web UI interface |
| GET | `/health` | Health check |
| GET | `/info` | Vector store statistics |
| GET | `/history` | Browse recorded requests with filters and pagination |
| POST | `/ingest` | Ingest documentation |
| POST | `/ask` | Ask a question |
| POST | `/search` | Search similar chunks |

#### Usage in API responses

`POST /ask` and `POST /ingest` include an additive `usage` object alongside
their existing fields. `POST /search` now returns an envelope (**breaking
change**) with `results` and `usage`:

```json
{
  "results": [
    {
      "text": "...",
      "module": "ROOT",
      "page_id": "ROOT:pages:index",
      "link": "ROOT:pages:index",
      "score": 0.91,
      "sources": {"hybrid": 1}
    }
  ],
  "usage": {
    "input_tokens": 120,
    "output_tokens": 45,
    "cache_read_tokens": 0,
    "cache_write_tokens": 0,
    "embedding_tokens": 8,
    "requests_count": 2,
    "tool_calls": 0,
    "cost_usd": 0.000123
  }
}
```

`cost_usd` is best-effort pricing from `genai-prices`; it is `null` when the
model/provider pricing is unknown and `0.0` when a request made no model calls.
Every HTTP request (`/ask`, `/search`, `/ingest`) is also written to the SQLite
request log with `source="http"`.

#### Request history

`GET /history` reads the SQLite request log without modifying it. Results are
ordered newest first and wrapped as `{"items": [...], "total": n}`, where
`total` counts all matching rows independently of the page. Query parameters:

| Parameter | Values | Default |
|-----------|--------|---------|
| `kind` | `ask`, `search`, `ingest` | all |
| `source` | `http`, `cli` | all |
| `status` | `ok`, `error` | all |
| `q` | case-insensitive substring of `request_text` | none |
| `limit` | positive integer, capped at `200` | `50` |
| `offset` | non-negative integer | `0` |

Each item contains stored request-log fields only: `id`, `created_at`, `kind`,
`source`, `status`, `error`, `duration_ms`, `backend`, `model`,
`retrieval_mode`, `request_text`, the token counts (`input_tokens`,
`output_tokens`, `cache_read_tokens`, `cache_write_tokens`,
`embedding_tokens`), `requests_count`, `tool_calls`, `cost_usd` (`null` when
pricing is unknown), `usage` (per-call breakdown), and `details`. Generated
answers, reasoning, citations, and retrieved chunk text are never included.

Unsupported `kind`, `source`, or `status` values and non-positive `limit` or
negative `offset` return `422`. If the configured request-log database does not
exist, the endpoint returns `{"items": [], "total": 0}` without creating the
file. Like the rest of the API, `/history` is unauthenticated; run DocOracle
only on a trusted network.

### Automatic store reload

A running server checks the store's `store_version.json` marker at the start of
each `/ask`, `/search`, `/info`, and `/ingest` request. When another process
(such as `docoracle update`) publishes a new generation, the
next request loads the new search state in a worker thread and rebuilds the
configured answer backend before swapping the in-memory snapshot. In-flight
requests finish on the snapshot they started with; later requests use the new
one. A successful `POST /ingest` updates the server's recorded marker directly
because its in-memory state is already current.

If reading the marker or loading the changed store fails, the error is logged,
the previous snapshot keeps serving, and a later request retries the reload.
Scope: only vector-store data is reloaded. Configuration (`config.yaml`,
secrets, prompt settings, MCP definitions) and already-open browser tabs (the
module dropdown and chunk count) are not refreshed.

### Web UI

Open `http://localhost:8000/ui` in your browser to access the web interface.

Features:
- Ask questions in natural language
- Filter by module
- View retrieved sources with links and clickable citations to the published site
- See token usage and cost in each answer's result metadata (unknown pricing is shown as `unknown`)
- Server-backed History browser (`GET /history`) with timestamp, kind, source,
  status, request text, duration, token/cost usage, kind filters, debounced text
  search, "Load more" pagination, and expandable row details (including a
  copyable `Trace ID` when the request was traced); clicking an `ask` row
  re-runs the question, while clicking a `search` row prefills the input
- Responsive design

#### UI Screenshot Description

The web UI provides:
- A text area for entering questions
- Module filter dropdown (populated from your documentation)
- Number of results selector
- Ask and Clear buttons
- Loading spinner during processing
- Answer display with formatted text
- Source references with clickable citations to the original documentation
- Server-backed History browser with expandable details (clicking an `ask` row
  re-runs the question; clicking a `search` row prefills the input)

## Commands

### `ingest`

```bash
docoracle ingest [OPTIONS]

Options:
  --antora-root TEXT    Path to Antora project root
  --chunk-size INTEGER  Chunk size in tokens (default: 512)
  --overlap INTEGER     Overlap between chunks (default: 50)
  --force               Re-embed all chunks, bypassing the embedding cache
  --test-mode           Show chunks without creating embeddings or updating the store
```

Re-running `ingest` synchronizes the store incrementally: unchanged chunks are
kept, changed chunks are replaced, new chunks are added, and removed chunks are
deleted for components loaded in the run plus components disabled via
`sources.disabled_sources`. Only text missing from the embedding
cache is sent to the embedding service. Pages that cannot be read are listed in
the summary and keep their stored chunks. `--test-mode` prints the parsed chunks
without creating embeddings or writing store files, and respects disabled
sources.

Prints a usage/cost summary and records the request in SQLite with
`source="cli"` (test mode does not record a request).

### `ask`

```bash
docoracle ask QUESTION [OPTIONS]

Arguments:
  QUESTION  The question to answer

Options:
  --module TEXT              Filter by module name
  --component TEXT           Filter by component name
  --version TEXT             Filter by version
  --k INTEGER                Number of chunks to retrieve
  --retrieval [hybrid|semantic|bm25]   Retrieval mode (default from config: hybrid)
  --show-sources             Show source links
  --show-context             Show retrieved context chunks
```

Prints a usage/cost summary (with `cost: unknown` when pricing is unavailable)
and records the request in SQLite with `source="cli"`.

### `search`

```bash
docoracle search TEXT [OPTIONS]

Arguments:
  TEXT  Text to search for similar chunks

Options:
  --k INTEGER                       Number of results
  --module TEXT                     Filter by module
  --retrieval [hybrid|semantic|bm25]  Retrieval mode (default from config: hybrid)
```

Prints a usage/cost summary and records the request in SQLite with `source="cli"`.

### `eval-retrieval`

```bash
docoracle eval-retrieval QUESTIONS [OPTIONS]

Arguments:
  QUESTIONS  YAML file with questions and the pages that answer them

Options:
  --k INTEGER                         Number of chunks to retrieve (default from config)
  --retrieval [hybrid|semantic|bm25]  Retrieval mode (default from config: hybrid)
```

Reports at which rank each expected page is found. See
[Retrieval evaluation](#retrieval-evaluation) for the file format.

### `info`

```bash
docoracle info
```

Shows information about the vector store (total chunks, count by module).

### `components`

```bash
docoracle components [OPTIONS]

Options:
  --antora-root TEXT      Path to Antora root (default: ./antora-docs)
  --list-sources          List content sources from playbook
  --clone                 Clone missing component repositories
  --ssh / --https         Use SSH URLs (default) or HTTPS
  --target-dir TEXT       Target directory for cloning
  --dry-run              Show what would be cloned without cloning
```

**Examples:**

```bash
# List all components from playbook
docoracle components --antora-root antora-docs --list-sources

# Clone all missing repos using SSH (default)
docoracle components --antora-root antora-docs --clone

# Clone using HTTPS URLs
docoracle components --antora-root antora-docs --clone --https

# Dry run to see what would be cloned
docoracle components --antora-root antora-docs --clone --dry-run

# Clone to a specific directory
docoracle components --antora-root antora-docs --clone --target-dir ./all-docs
```

**Note:** HTTPS URLs are automatically converted to SSH format (e.g.,
`https://git.example.com/doc/site` → `git@git.example.com:doc/site.git`).
Use `--https` to keep the original HTTPS URLs. Sources listed in
`sources.disabled_sources` are shown with `[disabled]` by `--list-sources` and
skipped by `--clone`.

### `update`

```bash
docoracle update
```

Clones or updates the component repositories listed in the configured Antora
root's playbook (skipping sources listed in `sources.disabled_sources`), then
re-ingests documentation using the same configured root.
When the root has no playbook (single component mode), cloning is skipped and
ingest still runs. Ingest runs even if a repository fails to clone or update;
the command then exits non-zero.

## Project Structure

```
docoracle/
├── src/
│   └── docoracle/
│       ├── core/
│       │   ├── __init__.py
│       │   ├── models.py           # Data models (Chunk, Document) - Pydantic
│       │   ├── config.py           # Configuration management - Pydantic
│       │   ├── atomic_io.py        # Atomic file replacement for store files
│       │   ├── llm_outputs.py      # Structured LLM output models
│       │   ├── loader.py           # Antora-aware AsciiDoc loader
│       │   ├── chunker.py          # Text chunker
│       │   ├── converter.py        # AsciiDoc -> Markdown conversion
│       │   ├── ingestion.py        # Shared incremental ingest orchestration
│       │   ├── embedding_cache.py  # Persistent embedding cache sidecar
│       │   ├── search_index.py     # SearchIndex Protocol, ScoredChunk, matches_filters
│       │   ├── semantic_index.py   # FAISS-backed semantic index
│       │   ├── bm25_index.py       # BM25 lexical index (German tokenizer)
│       │   ├── hybrid_searcher.py  # Composes semantic + BM25 via RRF
│       │   ├── usage.py            # Per-request usage collection + pricing
│       │   └── request_store.py    # SQLite request log (best-effort)
│       ├── backends/              # Interchangeable answer backends
│       │   ├── protocol.py        # AnswerBackend Protocol + shared result builder
│       │   ├── engine.py          # QAEngine: retrieve-then-answer
│       │   ├── agent.py           # QAAgent: tool-using pydantic-ai agent
│       │   ├── mcp.py             # MCP toolset construction + lifecycle
│       │   └── factory.py         # create_answer_backend (config-driven)
│       ├── api/
│       │   └── structured_llm_client.py  # Embeddings, chat, native structured output
│       ├── server/                # FastAPI app + static UI
│       └── cli.py                 # CLI interface
├── tests/
├── data/
│   ├── raw/                   # Original files (optional)
│   ├── processed/             # Processed files (optional)
│   └── vectorstore/           # on-disk vector store (see On-disk layout)
├── config.yaml                # Configuration
└── pyproject.toml
```

## Configuration

### Source Settings

```yaml
sources:
  antora_root: ./antora-docs  # Path to Antora project root or playbook directory
  disabled_sources:           # Playbook repository URLs to exclude
    - https://git.example.com/doc/example-repo
```

Configured entries in `disabled_sources` are matched against playbook source
URLs after normalization: trailing slashes and `.git` suffixes are ignored,
and HTTPS and SSH forms of the same host and repository path match. Disabled
sources are skipped during loading (including `ingest --test-mode`), cloning,
updating, and listing marks them with `[disabled]`. On the next `ingest`, stored
chunks belonging to disabled components are removed; remove an entry and
re-ingest to restore them. Single-component roots without a playbook ignore
this setting.

### Embedding Settings

```yaml
embedding:
  model: mistral-embed      # Embedding model
  api_key: ${LLM_API_KEY}  # API key (from env var)
  chunk_size: 512           # Tokens per chunk
  chunk_overlap: 50         # Token overlap between chunks
  rate_limit_delay: 0.1     # Delay between batch requests (seconds)
```

### Vector Store Settings

```yaml
vector_store:
  type: faiss              # Currently only FAISS supported
  path: ./data/vectorstore  # Storage directory
```

### Request Log Settings

```yaml
request_log:
  path: ./data/requests.db  # SQLite database (created on first request)
```

The request log stores one row per ask/search/ingest request from the HTTP
server (`source: http`) or CLI (`source: cli`), including UTC timestamp,
duration, backend/model, retrieval mode, options/counts, token and cost
columns, a per-call usage breakdown JSON, status/error, the request text
(question or search text; ingest stores options only), and a nullable
`trace_id` for correlating the row with an exported OpenTelemetry trace.
Generated answers, reasoning, citations, and retrieved chunk text are never
stored. Recording is best-effort: write failures are logged and never fail the
request. The schema is created lazily with `PRAGMA user_version = 2`, WAL mode,
and a busy timeout for concurrent CLI/server writers. Existing version-1
databases are upgraded in place with `ALTER TABLE requests ADD COLUMN trace_id
TEXT`, preserving all existing rows with `trace_id: null`.

`GET /history` items include `trace_id` (or `null` when no sampled trace was
recorded), and the web UI History expanded row details show the trace id as
copyable text when present.

### Tracing Settings

DocOracle can export OpenTelemetry traces for recorded ask, search, and ingest
requests, pydantic-ai agent runs, model requests, and tool executions
(including MCP tools and retrieval/summarization LLM calls) over OTLP/HTTP to
Grafana Tempo or any OpenTelemetry collector. Tracing is opt-in and disabled
by default:

```yaml
tracing:
  enabled: false                            # enable OTLP/HTTP trace export
  endpoint: http://localhost:4318/v1/traces # OTLP/HTTP traces URL (http/https)
  service_name: docoracle                   # service.name resource attribute
  include_content: false                    # include prompts/answers/tool data
  sample_ratio: 1.0                         # fraction of traces, in (0, 1]
```

- `endpoint` accepts an HTTP or HTTPS URL with a host. `${VAR}` resolution
  works here like any other config value, so
  `endpoint: ${OTEL_EXPORTER_OTLP_ENDPOINT}` can drive the endpoint from the
  environment. Invalid URLs, an empty `service_name`, and a `sample_ratio`
  outside `(0, 1]` fail configuration loading.
- `include_content` defaults to `false`: spans then carry timing, model and
  tool names, token usage, and status, but not prompts, completions, message
  history, tool arguments, or tool results. Setting it to `true` explicitly
  opts into exporting that content to the collector.
- `sample_ratio` samples whole traces (`ParentBased(TraceIdRatioBased)`), so a
  sampled trace keeps all of its parent/child spans together; `1.0` exports
  every trace.
- Each recorded ask, search, and ingest request from the HTTP server or CLI is
  wrapped in a request-level span that is the parent of the request's model
  and tool spans. Requests with no model calls (for example BM25 search or a
  fully cached ingest) still emit a request span. Failed requests mark the span
  with error status; with `include_content: false` only the exception type is
  recorded, not the exception message.
- When the request trace is sampled, its 32-hex-character `trace_id` is stored
  on the request-log row (success and error rows alike) and returned by
  `GET /history`; the History UI shows it as copyable text in the expanded row
  details. With tracing disabled or a sampled-out trace, `trace_id` is `null`.
- While our tracing runtime and a sampled span are active, server and CLI log
  lines include `trace_id` and `span_id` so logs correlate with the same trace
  (including exception-handler log lines after the route span unwinds). When
  tracing is disabled or no span is active, log output is unchanged.

Export is best-effort: with tracing disabled no tracer provider or exporter is
created and no network activity occurs; with tracing enabled the exporter uses
batched background export and errors are logged/dropped by the OpenTelemetry
pipeline rather than failing ask, search, or ingest requests. The endpoint is
not contacted at startup, so an unreachable collector does not prevent startup.

Example for Grafana Tempo at `http://atlas:4318/v1/traces`:

```yaml
tracing:
  enabled: true
  endpoint: http://atlas:4318/v1/traces
  service_name: docoracle
```

Tracing lifecycle: one tracer provider is created per process and reused by
all agents and LLM clients. Pending spans are flushed and the provider is shut
down on FastAPI server shutdown, at CLI exit, and by an `atexit` fallback.
Tracing settings are read once at startup; changing them requires a process
restart.

### Retrieval & Generation

```yaml
retrieval:
  top_k: 5                 # Number of chunks to retrieve
  mode: hybrid             # hybrid | semantic | bm25 (default: hybrid)
  rrf_k: 60                # RRF damping constant
  prefetch_k: 20           # Per-retriever prefetch before fusion (default: 4 * top_k)
  bm25_min_score_ratio: 0.5 # Drop BM25 hits below this fraction of the top score (0 disables)
  bm25:
    k1: 1.5
    b: 0.75
    stemming: german       # none | german | english | ...
    stopwords: true
    min_token_length: 2

generation:
  model: mistral-small-latest  # Chat model for answers
  temperature: 0.3        # Sampling temperature
  max_context_length: 16000 # Max tokens of retrieved context (engine backend); raise it with top_k

llm:
  api_url: https://api.mistral.ai/v1  # Base URL for LLM API
  timeout: 120           # Timeout per API request in seconds
  # api_key: ${CHAT_API_KEY}  # Only if chat needs a different key than embedding.api_key
```

Any vendor with an OpenAI-compatible endpoint works here — the client
routes requests through pydantic-ai's bundled OpenAI provider against
``llm.api_url``, so no vendor-specific optional package is required
(e.g. no need for ``pydantic-ai-slim[mistral]``).

### Custom Prompts

Customize the system and user prompts:

```yaml
prompts:
  system: |
    You are a helpful assistant...
  user: |
    Question: {question}
    Context: {context}
    Answer:
```

`prompts.user` is used by the `engine` backend as the prompt template and
supports the `{question}` and `{context}` placeholders. The `agent` backend sends
the question directly and uses only `prompts.system` (plus the MCP guidance
addendum for runs where MCP toolsets are actually mounted).

## Answer Backends

Two interchangeable answer backends live under `src/docoracle/backends/`. Select one with
`docoracle.backend` in `config.yaml`; both honor the same retrieval inputs and return
the same detailed result shape, so the CLI and HTTP API are backend-agnostic.

```yaml
docoracle:
  backend: engine   # engine (default) | agent
```

- **`engine`** — deterministic retrieve-then-answer: one retrieval pass, one
  generation. This is the default and the fallback.
- **`agent`** — a pydantic-ai agent with retrieval, summarization, and
  current-time tools that decides for itself whether to retrieve. Useful for
  multi-hop or adaptive retrieval, at the cost of determinism and extra LLM
  calls.

### Built-in agent tools

The `agent` backend always mounts three built-in tools: `retrieve_documents`,
`summarize`, and `get_current_time`. The current-time tool cannot be disabled
(it is mounted with or without MCP servers) and reports the current date and
time in the configured IANA timezone — including the zoned ISO datetime,
timezone name, UTC offset, weekday, and corresponding UTC time.

```yaml
docoracle:
  backend: agent
  agent:
    timezone: Europe/Berlin  # IANA timezone name; defaults to UTC
    max_requests: 12         # model requests per run; default 12
    max_tool_calls: 10       # successful tool calls per run; default 10
```

`docoracle.agent.timezone` defaults to `UTC`, so answers do not depend on the
host or container timezone. Set it to an IANA name such as `Europe/Berlin` for
local time; values are validated when configuration loads and an unknown name
fails with an error naming the value. The engine backend ignores this setting
and mounts no tools.

`max_requests` and `max_tool_calls` bound an agent run so a model cannot loop
indefinitely on repeated tool calls (pydantic-ai's default request limit is 50).
Both must be positive integers. When a run exceeds either limit it fails with a
clear `AgentLimitError` error naming the configured limits, and the error is
recorded in the request log like any other failed request.

Repeated identical tool calls within one run are also blocked before execution:
the tool is not run again, its previous result (or failure notice) is returned,
and on the next model turn all tools are removed so the model must answer with
the results it already has instead of looping.

### MCP tools

Under the `agent` backend you can expose tools from external
[Model Context Protocol](https://modelcontextprotocol.io) servers. List them
under `docoracle.agent.mcp_servers`; each entry selects a `transport` and
carries only that transport's fields. The retrieval tool stays always on and is
never toggleable — MCP servers only add tools alongside it.

Enabled servers connect at startup and their metadata is snapshotted for
routing (configured name, server implementation info, server instructions, and
the name/title/description of model-visible tools; hidden tools are excluded).
Before each question a structured classifier compares the question with that
catalog and selects only servers whose tools clearly cover an action or
live-data request. On documentation, concept, or configuration questions —
even when the topic overlaps — and on ambiguous/uncertain matches, unknown
server ids, classifier errors, timeouts, or malformed output, no MCP toolsets
are mounted for the run and the agent answers with document search and its
built-in tools. Routing decisions and fallback reasons are logged, and the
classifier call is recorded in per-request usage under the `routing` phase.

```yaml
docoracle:
  backend: agent
  agent:
    mcp_servers:
      - name: home_assistant          # required, unique, used in logs/errors
        transport: stdio
        command: uvx                  # stdio only: executable name
        args: ["mcp-server-home-assistant"]  # stdio only: optional arguments
        env:                          # stdio only, optional
          HA_URL: ${HA_URL}           # ${VAR} is resolved by the config loader
        enabled: true                 # default true
      - name: web_search
        transport: streamable-http
        url: https://example.com/mcp  # streamable-http only
        headers: {}                   # streamable-http only, optional
        verify: true                  # streamable-http only, TLS verification (default true)
        enabled: false
```

- **Transports**: `stdio` (spawns a subprocess) and `streamable-http` (connects
  to a remote endpoint). Legacy SSE is not supported.
- **Validation**: an unknown transport, a `stdio` entry missing `command`, a
  `streamable-http` entry missing `url`, a duplicate `name`, or a field from the
  wrong transport fails configuration loading.
- **Fail fast, lenient runtime**: every *enabled* server must connect when the
  process starts (the server's lifespan or the CLI invocation); if one cannot,
  startup fails immediately with an error naming the server. Once running, a
  server that dies mid-tool-call surfaces the error to the model as a normal
  tool error instead of crashing the request.
- **Metadata-based routing**: enabled servers are connected once at startup and
  their metadata is snapshotted. Each question routes to a clearly matching
  subset of servers (including none); unselected servers' tools are never
  mounted for that run. Documentation/configuration questions and uncertain or
  failed routing default to document search.
- **Long-lived connections**: connections open once at startup/for the CLI
  invocation and are reused across requests; they are never opened per request,
  and selecting an already-connected toolset for a run does not reconnect it.
- **Request logging**: each executed MCP tool call is logged at INFO with the
  server name, tool name, arguments, duration, and error details on failure.
  Routing decisions and fallback reasons are also logged.
- **No runtime bundling**: stdio servers assume the host provides the runtime
  (e.g. `uvx`) and the server package. DocOracle does not install them.
- **Engine unaffected**: with `docoracle.backend: engine`, no MCP server is
  contacted and no MCP toolsets are constructed. MCP entries are still validated
  when configuration loads.
- **Prompt guidance**: when at least one MCP toolset is mounted for a run, the
  agent instructions state that the model may use the mounted tools, should only
  call tools necessary for the user's explicit request, should not perform
  unrequested tool actions or extra configuration (such as timers, schedules,
  brightness, presets, or layouts unless explicitly requested), should discover
  valid identifiers (such as device names) through the server's listing tool
  and pass exact configured names rather than inferring them from hostnames or
  documentation labels, should treat successful tool calls as complete without
  repeating them or overwriting an applied preset/configuration, and should
  reference external results with their URLs inline rather than expecting them
  to resolve as documentation citation labels. With no MCP toolsets mounted for
  a run the configured `prompts.system` is used unchanged. If your custom
  `prompts.system` forbids external sources (for example a “do not reference
  external sources” rule), remove that rule when enabling MCP web search; the
  guidance is appended to your prompt, not a replacement for it.

### Example: Brave Search (MCP web search)

[Brave Search MCP Server](https://www.npmjs.com/package/@brave/brave-search-mcp-server)
exposes web search over MCP `stdio`. Prerequisites: **Node.js** (so `npx` is
available on the host) and a **Brave Search API key** from
<https://brave.com/search/api/>. DocOracle does not install the Node.js runtime
or the server package.

```yaml
docoracle:
  backend: agent
  agent:
    timezone: Europe/Berlin
    mcp_servers:
      - name: brave_search
        transport: stdio
        command: npx
        args: ["-y", "@brave/brave-search-mcp-server"]
        env:
          BRAVE_API_KEY: ${BRAVE_API_KEY}
```

`.env`:

```bash
BRAVE_API_KEY=your-brave-search-api-key
```

The same example is present (disabled) in `config.yaml`; enable the entry and
switch `backend` to `agent` after installing Node.js and setting
`BRAVE_API_KEY`. Search remains MCP-provided — DocOracle adds no built-in search
client or credentials. If a custom `prompts.system` forbids external sources,
remove that rule when enabling web search.

### Example: openHAB

[openHAB](https://www.openhab.org/addons/integrations/mcp/) ships an MCP server
add-on that exposes your smart home's items, things, and rules over streamable
HTTP.

1. Install the **Model Context Protocol (MCP) Server** add-on in openHAB
   (**Settings → Add-on Store → System Integrations**). It listens on
   `http://<your-openhab>:8080/mcp`.
2. Create an API token in openHAB (**Profile → API Tokens**). The token starts
   with `oh.`.
3. Point DocOracle at it:

```yaml
docoracle:
  backend: agent
  agent:
    mcp_servers:
      - name: openhab
        transport: streamable-http
        url: http://openhab:8080/mcp
        headers:
          Authorization: ${OPENHAB_AUTH_HEADER}  # value: "Bearer oh.YOUR_TOKEN"
```

`.env`:

```bash
OPENHAB_AUTH_HEADER="Bearer oh.YOUR_TOKEN"
```

`${VAR}` substitution only applies when the entire value is `${VAR}`, so put
the full `Bearer ...` value in the environment variable rather than writing
`Bearer ${OPENHAB_API_TOKEN}` in the header. Use the endpoint reachable from
the DocOracle host; for HTTPS with a self-signed or expired certificate, set
`verify: false` on the server entry (or configure the host to trust the
certificate).

## Structured Outputs

Answers are requested and validated through pydantic-ai's **native structured
output** (`output_type=AnswerResponse`): the provider is told the response
schema, and the result is a validated Pydantic object — no prompt-embedded JSON
schema and no regex/heuristic parsing. If a model returns something that does
not conform to the schema, generation fails loudly instead of fabricating an
answer.

The default `AnswerResponse` model includes:
- `answer`: The generated answer text
- `confidence`: Optional confidence score (0.0-1.0)
- `citations`: List of source citations using compact labels (e.g. `IT > Medien #fotografie`)
- `reasoning`: Optional chain-of-thought

## How It Works

For a fuller mental model of the system — including the two phases, the core
concepts, and the [browser session workflow](docs/concepts.md) — see
[`docs/concepts.md`](docs/concepts.md).

1. **Ingestion**: Documents are loaded, parsed for Antora metadata, split into chunks, and embedded
2. **Storage**: The store under `./data/vectorstore/`:
   - `chunks.pkl` — canonical chunk list (source of truth)
   - `index.faiss` — FAISS embedding vectors for semantic search
   - `_id_map.pkl` — FAISS position to chunk ID sidecar
   - `bm25.pkl` — tokenized corpus for lexical search (German stemming applied)
   - `embedding_cache.pkl` — cached chunk embeddings (keyed by model + text hash)
   - `store_version.json` — generation ID marking the last completed publication
3. **Query**: The question runs through one or both indices:
   - **Semantic**: embedding is compared via L2 nearest neighbor
   - **BM25**: the question is tokenized with the same German pipeline and scored
   - **Hybrid** (default): both paths run, fused via Reciprocal Rank Fusion
4. **Provenance**: Each retrieved chunk records which retriever(s) found it (e.g. `{semantic: 1, bm25: 4}`) — surfaced in CLI `--show-context` output and in the API `source_details` field (each entry carries `sources`)
5. **Answer**: Top-k chunks (after fusion) form the LLM context; provenance is excluded from the prompt
6. **Citation**: Answers cite sources with compact labels such as `IT > Medien #fotografie`; resolved citations link to the published Antora page when `antora_site.url` is configured

### On-disk layout

```
./data/vectorstore/
  ├── chunks.pkl          # canonical chunk list
  ├── index.faiss         # FAISS vectors (semantic index)
  ├── _id_map.pkl         # FAISS position -> chunk ID sidecar
  ├── bm25.pkl            # tokenized corpus + BM25 params
  ├── embedding_cache.pkl # cached chunk embeddings (model + text hash)
  └── store_version.json  # generation ID of the last completed publication
```

Each data file is written atomically: it is staged in a temporary file in the
same directory and swapped in with `os.replace`. `HybridSearcher.save()` writes
`store_version.json` with a fresh random generation ID as the very last step,
only after every data file is in place. A failed save removes its temp files and
leaves the marker unchanged (or absent), so the running server's marker-based
freshness check never reloads a partially written store. Legacy stores without a
marker still load normally.

> **Breaking change**: prior versions stored only `metadata.pkl` + `index.faiss`. After upgrading, run `docoracle ingest` (add `--force` to bypass the embedding cache) to populate the new layout.

## Document Linking

Each chunk stores metadata that allows linking back to the original documentation:

- `module`: Antora module name
- `component`: Component name from antora.yml
- `version`: Component version
- `page_id`: Antora page ID (e.g., `module:pages:installation`, or `module:pages:guides/installation` for a page in a subfolder)
- `section_id`: AsciiDoc section ID

Chunks expose a compact, human-readable citation label built from the component
display title (falling back to the component identifier), the module when it is
not `ROOT` or a duplicate of the component label, the document title when
present, and the section anchor when present. For example, a chunk in component
`IT`, module `Medien`, document `Technik im Wohnzimmer`, section
`technik-wohnzimmer` has the label
`IT > Medien > Technik im Wohnzimmer #technik-wohnzimmer`.

This label is the citation vocabulary given to the model: both the engine's
`[Source N: ...]` context markers and the agent retrieval tool return the
compact label instead of the internal `module:pages:page#section` link. The
internal link is still available as `link` for compatibility, and returned
citations are resolved against both the compact label and the legacy internal
link.

In detail, `POST /ask` exposes the resolved citations as an additive
`citation_details` list aligned with `citations` (each entry has `citation`,
`label`, `link`, and `url`, with `label`/`link`/`url` null when unresolved).
The backend's internal `chunk_details` entries also include `citation_label`
alongside the legacy `link`. In the web UI, resolved citations render as clickable chips showing
the compact label when a published URL can be derived via `antora_site.url`;
without a configured site URL they render as plain label text, and unresolved
citations stay plain text.

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Install the git hooks (runs ruff, basedpyright and pytest on commit)
pre-commit install

# Run all hooks on demand
pre-commit run --all-files

# Run tests
pytest

# Lint and format
ruff check src/ tests/
ruff format src/ tests/

# Type-check
basedpyright src/
```

### MCP routing evaluations

The live routing evaluation suite lives in the top-level `evals/` directory
(`evals/mcp_routing/`). It checks the real `MCPRoutingClassifier` against
curated English and German questions and fixture MCP catalogs using the
configured production generation model and routing instructions. It opens no
MCP server connections and calls no MCP tools. Fixture catalogs include generic
services, a realistic openHAB smart-home setup alongside a competing LED
controller, a dedicated ledz LED-controller catalog, and a dedicated Lyrion
Music Server catalog.

The evaluation suite is separate from the default unit tests: bare `pytest`
only collects `tests/`. Run the suite explicitly with an `LLM_API_KEY` set (for
example in `.env`):

```bash
pytest evals/
```

The run prints each case's question, expected and selected server ids, and
classifier rationale, plus per-category exact/false-positive/miss counts and
the resolved generation model name. In GitHub Actions, it also writes a
Markdown report to the job's step summary with the same results, token usage,
request counts, and estimated USD cost (or `unknown` when pricing is
unavailable). Documentation/configuration, uncertain, and adversarial cases
require zero false positives (any selected server fails the run). Positive
cases must exactly match the expected server ids at a rate of at least `0.90`;
override the threshold with `MCP_ROUTING_EVAL_THRESHOLD` (a number between `0`
and `1`):

```bash
MCP_ROUTING_EVAL_THRESHOLD=0.95 pytest evals/
```

CI runs the evaluation suite only on pushes to `main`, never on pull requests,
using the `LLM_API_KEY` repository secret. A missing secret fails the
`routing-eval` job with an explicit configuration error.

### Retrieval evaluation

To check whether retrieval finds the right pages in your own documentation, list
questions with the pages that answer them:

```yaml
- question: How often does the pump run?
  pages: [garden/modules/ROOT/pages/watering.adoc]  # component/source file
```

```bash
docoracle eval-retrieval data/retrieval_eval.yaml                   # configured mode
docoracle eval-retrieval data/retrieval_eval.yaml --retrieval bm25  # offline
```

The report shows the rank of the first chunk from an expected page and lists
misses. It only reads the existing store. `hybrid` and `semantic` send each
question to the embedding service. Git ignores `data/`, so questions about
private documentation stay local.

## License

MIT License
