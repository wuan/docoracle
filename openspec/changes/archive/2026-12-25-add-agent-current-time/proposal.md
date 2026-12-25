# Proposal

## Why

The agent backend cannot answer time-sensitive questions because the model has no
reliable clock, and deployments such as `uranos` run in UTC while users may expect
local time. Separately, MCP web-search servers can already be mounted, but the
agent prompt tells the model to use only documentation context and not reference
external sources, making those tools hard to use without hand-editing prompts.

## What Changes

- Add an always-on built-in `get_current_time` tool to the agent backend that
  returns the current time in a configured IANA timezone plus UTC.
- Add `docoracle.agent.timezone` configuration (default `UTC`), validated at
  config load; ensure `zoneinfo` data is available (via `tzdata` dependency).
- Add agent instruction guidance for mounted MCP tools: the model may use them and
  should cite external results with their URLs inline instead of expecting them to
  resolve as documentation citations.
- Document a concrete MCP web-search configuration example alongside the existing
  MCP docs. Search itself remains MCP-provided; no built-in search client, provider
  code, or credentials are added in this change.
- Engine backend and retrieval behavior remain unchanged.

## Capabilities

### New Capabilities

- `agent-builtin-tools`: always-on built-in tools of the agent backend, starting
  with the configurable-timezone current-time tool.

### Modified Capabilities

- `agent-mcp-tools`: agent instructions permit using mounted MCP tools and
  reference external results with inline URLs; docs include a concrete web-search
  example.

## Impact

- `src/docoracle/core/config.py`: add `agent.timezone` with IANA validation.
- `src/docoracle/backends/agent.py`: add `CurrentTimeTool`, mount it always-on, and
  extend agent instructions when MCP tools are mounted.
- `pyproject.toml` / lockfile: add `tzdata` fallback dependency for timezone data.
- `config.yaml` / `README.md`: document timezone setting, current-time tool, and a
  concrete MCP web-search example.
- Tests: timezone validation, current-time tool output (frozen clock), tool
  mounting, and instruction guidance with/without MCP tools.
