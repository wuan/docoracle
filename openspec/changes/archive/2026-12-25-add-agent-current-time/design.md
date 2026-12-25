# Design

## Context

See proposal.md for motivation. Current state:

- `QAAgent.__init__` (`src/docoracle/backends/agent.py`) always mounts internal
  `Tool`s for retrieval and summarization via `tools=[...]`; enabled MCP servers
  are mounted separately via `toolsets=[...]`. The system prompt comes verbatim
  from `config.prompts.system`.
- `AgentConfig` (`src/docoracle/core/config.py`) currently contains only
  `mcp_servers`, validated as a discriminated union on `transport`.
- `Config.from_yaml` resolves `${VAR}` before validation; any timezone field
  inherits that resolution.
- MCP connections are owned by entry points (`server/main.py`, `cli.py`) via
  `MCPToolsetManager`; built-in tools need no lifecycle.

## Goals / Non-Goals

**Goals:**

- A deterministic, always-on way for the agent to read the current date/time.
- Operator-configurable IANA timezone with UTC as the safe default (e.g. for
  `uranos` running in UTC).
- Make mounted MCP tools usable despite the documentation-only system prompt.
- Provide one concrete MCP web-search configuration example.

**Non-Goals:**

- Building a native web-search client, provider abstraction, or API-key handling
  in DocOracle.
- Changing citation-detail schema (`citation_details`) to resolve web URLs.
- Per-tool MCP toggles, per-request timezone override, or timezone-aware
  retrieval/ingestion.
- Changes to the engine backend.

## Decisions

### Timezone is an IANA name validated at config load, defaulting to UTC

Add `timezone: str = "UTC"` to `AgentConfig` with a Pydantic field validator that
calls `ZoneInfo(value)` and raises a clear validation error on failure. Using
IANA names (instead of a UTC offset) means DST transitions are correct without
configuration changes. Defaulting to UTC keeps answers independent of where the
host runs; an operator who wants local time sets e.g. `Europe/Berlin`, and
`uranos` works unchanged.

*Alternatives considered:*
- **Host-local timezone by default** — rejected; answers would silently depend on
  the container/host environment.
- **Numeric offset like `+01:00`** — rejected; breaks across DST and is not an
  IANA zone.
- **Per-request timezone argument** — deferred; operator config is enough and
  avoids exposing timezone selection to the model.

### Add `tzdata` as a dependency

`zoneinfo` reads the system tz database; minimal container images may omit it.
Declaring the `tzdata` package provides the fallback database so `ZoneInfo`
resolution works on `uranos`-style images without relying on OS packages.

*Alternatives considered:*
- **Depend on the base image shipping tzdata** — rejected; failure would only
  appear at runtime/config load in some environments.
- **Hardcode offsets** — rejected; loses DST and zone-name semantics.

### `CurrentTimeTool` is an always-on built-in with an injectable clock

Implement `CurrentTimeTool` beside `RetrievalTool` and `SummaryTool` in
`backends/agent.py`, exposing a pydantic-ai `Tool` (name `get_current_time`) and
mounted unconditionally in `QAAgent.__init__`'s `tools=[...]`. It accepts an
injectable `now` callable so tests freeze the clock instead of patching datetime
globals. A call formats the current time in `ZoneInfo(timezone)` and includes
timezone name, UTC offset, weekday, and corresponding UTC time. Errors are
impossible for the normal path because the timezone is validated at config load.

*Alternatives considered:*
- **Inject current time into the system prompt on every request** — rejected;
  prompt text changes per request (bad for caching/diffs), and the task asked for
  tooling.
- **Make it opt-in** — rejected for now; it is harmless, needs no credentials, and
  matches the always-on retrieval/summarization tools.
- **MCP time server** — rejected; unnecessary external runtime for a stdlib
  capability.

### Agent instruction addendum only when MCP toolsets are mounted

When `self.mcp_toolsets` is non-empty, `QAAgent` appends a short fixed addendum to
`config.prompts.system` telling the model it may use mounted tools and must cite
external results with URLs inline. When no MCP toolsets are mounted, instructions
remain exactly `config.prompts.system` so existing behavior and tests are
unchanged.

*Alternatives considered:*
- **Always append the addendum** — rejected; alters the no-MCP agent's prompt and
  contradicting the configured "documentation only" prompt unnecessarily.
- **Edit the default `prompts.system` in config/docs** — rejected as the only
  mechanism; user overrides would still contain the conflicting prohibition.
  Document that users with a custom prompt containing a "no external sources" rule
  should remove that rule when enabling MCP search.
- **Extend `citation_details` for web URLs now** — deferred; inline URLs satisfy
  basic web search and avoid touching the shared result contract.

### Readme shows one verified MCP search server

Document the official Brave Search MCP server in README/config example:
`npx -y @brave/brave-search-mcp-server` over `stdio` with
`env: {BRAVE_API_KEY: ${BRAVE_API_KEY}}`. It is a maintained package supporting
stdio and requires an API key via env, matching DocOracle's existing `${VAR}`
resolution and fail-fast transport model.

*Alternatives considered:*
- **DuckDuckGo/keyless server** — rejected for the primary example; more fragile
  and rate-limited.
- **Remote streamable-http endpoint** — keep the existing generic docs; Brave
  stdio is the simplest copy-paste example.

## Risks / Trade-offs

- **More tools increase prompt size and model choice** → Current-time tool is
  one small schema; always-on MCP tool sets remain whole-server granularity as
  before.
- **Custom system prompts may still forbid external sources** → Addendum is
  appended in addition to the user's prompt; README notes to remove conflicting
  "no external sources" instructions when enabling web search.
- **Brave example requires Node.js (`npx`) and an API key** → Document the host
  prerequisite and env var setup clearly; users can substitute any MCP search
  server.
- **`zoneinfo` may lack database in minimal images** → Ship `tzdata` dependency
  and test `Europe/Berlin`/`UTC` resolution.
- **Tool output could drift with locale** → Format ISO-8601 timestamps and
  offsets explicitly rather than locale-dependent strings.

## Migration Plan

1. Add `tzdata` dependency and refresh lockfile.
2. Add `AgentConfig.timezone` with validator; default `UTC` keeps existing
   configs valid.
3. Add `CurrentTimeTool` and mount in `QAAgent`; append conditional MCP
   instruction addendum.
4. Update README/config docs with timezone, current-time tool, and Brave MCP
   web-search example.
5. Rollback: remove tool/config field/addendum; no stored data or migration
   required. Engine backend unaffected throughout.
