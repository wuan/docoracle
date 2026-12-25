# Tasks

## 1. Configuration and dependencies

- [x] 1.1 Add `TracingConfig` (`enabled=false`, `endpoint=http://localhost:4318/v1/traces`, `service_name=docoracle`, `include_content=false`, `sample_ratio=1.0`) and a top-level `tracing` field to `Config` in `src/docoracle/core/config.py`; verify existing configs load unchanged (test)
- [x] 1.2 Validate `endpoint` is an HTTP/HTTPS URL with a host, `service_name` is non-empty after stripping, and `sample_ratio` is in `(0, 1]`; verify each invalid case fails config loading with an error naming the field (tests in `tests/test_tracing_config.py`)
- [x] 1.3 Verify `${VAR}` in `tracing.endpoint` and `tracing.service_name` is resolved by `Config.from_yaml` (test with monkeypatched env)
- [x] 1.4 Add `opentelemetry-sdk` and `opentelemetry-exporter-otlp-proto-http` as explicit dependencies in `pyproject.toml`, update `uv.lock`, and verify the OTLP HTTP exporter and SDK import in a clean `uv run` environment
- [x] 1.5 Add a commented `tracing` block to `config.yaml` matching the defaults and document the block (including `${VAR}` endpoint support and the `include_content` privacy default) in `README.md`; verify the example values match `TracingConfig` defaults (test or inspection)

## 2. Tracing runtime (`src/docoracle/core/tracing.py`)

- [x] 2.1 Create `src/docoracle/core/tracing.py` with `configure_tracing(config) -> TracingRuntime | None`, returning `None` and creating no provider/exporter when disabled; verify disabled mode leaves `get_instrumentation_settings()` as `None` and imports no exporter instance (test)
- [x] 2.2 When enabled, build a `TracerProvider` with resource attributes `service.name` (configured value) and `service.version`, a `BatchSpanProcessor(OTLPSpanExporter(endpoint=...))`, and `InstrumentationSettings` mapped from config (`include_content`, `include_binary_content`, `include_message_history` follow `include_content`; `include_model_request_parameters=False`); verify settings mapping and resource attributes (tests using an injected `InMemorySpanExporter`)
- [x] 2.3 Apply `ParentBased(TraceIdRatioBased(sample_ratio))` sampling; verify ratio `1.0` exports every trace and a reduced ratio drops traces deterministically while keeping parent/child spans of sampled traces together (test)
- [x] 2.4 Make `configure_tracing` idempotent (one provider per process) and add `shutdown_tracing()` that force-flushes and shuts down the provider and clears state; verify repeated configure calls reuse the provider and shutdown exports pending spans then allows fresh configuration (test)
- [x] 2.5 Support test injection of a span exporter (e.g. internal helper parameter) without exposing it in user config; verify tests never contact a real collector
- [x] 2.6 Register an `atexit` fallback that calls `shutdown_tracing()` so pending spans flush on ordinary interpreter exit; verify the hook is registered once and tolerates already-shutdown state (test)

## 3. Pydantic-ai instrumentation wiring

- [x] 3.1 In `QAAgent.__init__` (`src/docoracle/backends/agent.py`), ensure tracing is configured from `config.tracing` and add the `Instrumentation(settings=...)` capability alongside `ToolLoopGuard` when enabled; verify a question answered via the retrieval tool emits an agent run span, model request span(s), and a tool execution span (test with in-memory exporter and stubbed model)
- [x] 3.2 Verify a tool call to a mocked MCP tool emits a tool execution span naming that tool under the agent run span (test, mocked toolset, no network)
- [x] 3.3 In `StructuredLLMClient` (`src/docoracle/api/structured_llm_client.py`), pass `instrument=<settings>` to all direct `model_request*` calls when enabled and `instrument=False` when disabled, and attach `Instrumentation(settings=...)` to the cached structured-output `Agent`; verify direct chat/stream/structured calls emit spans and disabled mode passes `False` (tests with in-memory exporter and stubbed model/network)
- [x] 3.4 Verify a `StructuredLLMClient` call made inside an agent tool handler produces a model-request span nested under the active tool execution span (test)
- [x] 3.5 Verify an engine-backend ask with tracing enabled emits direct model request span(s), and verify agent/engine outputs, usage summaries, and request-log rows are unchanged compared to tracing disabled (tests)
- [x] 3.6 Verify default `include_content: false` spans omit prompts, completions, message history, tool arguments, and tool results, while `include_content: true` records content (tests with in-memory exporter)

## 4. Best-effort export

- [x] 4.1 Ensure exporter construction does not connect at startup and export failures are swallowed/logged by the pipeline; verify an ask request succeeds and returns its normal response when the exporter raises on export (test with a failing exporter and stubbed backend/model)
- [x] 4.2 Verify tracing disabled performs no exporter network activity and leaves search/ingest/ask behavior and response shapes identical to before (test with a monkeypatched exporter class asserting it is never instantiated)
- [x] 4.3 Document best-effort export semantics and a Grafana Tempo example (`endpoint: http://atlas:4318/v1/traces`, `service_name: docoracle`) in `README.md`; verify the documented YAML parses and validates as a `Config`

## 5. Entry-point lifecycle

- [x] 5.1 In the FastAPI `lifespan` (`src/docoracle/server/main.py`), configure tracing from the loaded config at startup and call `shutdown_tracing()` in `finally` so spans flush on graceful shutdown, without disrupting the existing MCP lifecycle; verify with `TestClient` and an in-memory exporter that `/ask` spans are exported and shutdown flushes/shuts down the provider (test)
- [x] 5.2 Wrap CLI command execution in `src/docoracle/cli.py` with a tracing session (configure from the loaded config before building clients/agents and shut down in `finally`); verify a CLI `ask`/`search` invocation with tracing enabled flushes pending spans and one with tracing disabled creates no exporter (tests using `CliRunner` and in-memory/monkeypatched exporter)
- [x] 5.3 Document lifecycle behavior (one provider per process, flush on server shutdown and CLI exit, restart required for config changes) in `README.md`; verify the README tracing section covers all `tracing` fields and defaults

## 6. Verification

- [x] 6.1 Run the full test suite (`pytest`), `ruff check`, `ruff format --check`, and `basedpyright src/` and verify all pass
- [x] 6.2 Confirm no test in the suite requires or contacts a real OTLP collector/Tempo, and that no existing spec behavior (answers, usage, request log, MCP) regressed
- [x] 6.3 Run `openspec validate add-otel-tracing --strict` and verify the change validates cleanly

## Workflow follow-up

- Archive the change after review and implementation are confirmed.
