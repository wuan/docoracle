# Proposal

## Why

Currently every enabled MCP server's tools are mounted on the agent for every
question, so the model can reach for external tools even when the question is
about the documentation. This blurs the boundary between document search and
external tools and increases the chance of wrong or unnecessary tool use. MCP
servers should only be considered when a question clearly matches what a
server's own metadata says it does; otherwise the agent must fall back to
document search.

## What Changes

- Snapshot each enabled MCP server's metadata (configured name, `server_info`,
  `instructions`, and model-visible tool names/titles/descriptions) at startup
  after connections are established.
- Before each agent run, classify the question against that metadata and select
  any clearly matching subset of servers, or none.
- Mount only the selected MCP toolsets for that run; when nothing matches (or
  the classifier is unsure, fails, or returns an unknown server), mount no MCP
  toolsets and use unchanged system instructions with document search.
- Append the mounted-tool guidance only when MCP toolsets are actually mounted
  for the run.
- Log routing decisions and record classifier model usage.
- **BREAKING**: enabled MCP servers are no longer unconditionally exposed to the
  agent; their tools are only available for questions that clearly match their
  metadata.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `agent-mcp-tools`: tool availability changes from unconditional registration
  of every enabled server to metadata-based per-request routing with
  fail-closed fallback to document search; guidance is appended only for
  mounted toolsets.

## Impact

- `src/docoracle/backends/agent.py`: per-run toolset selection, instructions,
  routing integration.
- `src/docoracle/backends/mcp.py`: startup metadata catalog snapshot from
  connected toolsets.
- Classifier using the existing structured LLM client/model configuration and
  usage recording.
- `tests/test_agent_mcp.py` and related agent tests.
