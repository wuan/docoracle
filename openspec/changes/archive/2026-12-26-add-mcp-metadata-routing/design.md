# Design

## Context

See `proposal.md` for the motivation. The current agent mounts every enabled
MCP toolset on its constructor and appends `MCP_TOOLS_INSTRUCTION` whenever any
toolset exists. MCP connections are long-lived and owned by the server lifespan
or CLI invocation via `MCPToolsetManager`.

The metadata needed for routing is only available after a toolset has
connected: `MCPToolset.server_info`, `instructions`, and `list_tools()` (which
mirrors the model-visible tool filtering used when tools are exposed).

## Goals / Non-Goals

**Goals:**

- Route per question using only metadata the connected MCP servers expose.
- Select any clearly matching subset of servers; default to no MCP tools on
  ambiguity or failure.
- Keep MCP connections long-lived and open once per process/invocation.
- Preserve the always-on built-in retrieval, summarization, and time tools.

**Non-Goals:**

- New per-server routing configuration fields in this change.
- Refreshing the metadata catalog live when a server changes tools at runtime.
- Routing in the `engine` backend.
- Selecting individual tools within a server.

## Decisions

### Startup metadata snapshot

After `MCPToolsetManager` enters its connections, build a routing catalog with
one entry per enabled server: configured `name` as the routing id, `server_info`
(name/title/version), optional `instructions`, and the name/title/description of
model-visible tools only. The catalog is plain data owned by the agent and is
built once at startup.

- Why: metadata is connection-scoped and the connections are already long-lived;
  snapshotting once avoids per-request MCP round trips.
- Alternative: query metadata per request. Rejected for latency and extra load;
  live tool-list changes are rare enough to defer.

### Structured LLM classifier over metadata

Route each question with one structured model call using the existing
generation model and client conventions at temperature 0. The prompt contains
the question and the catalog serialized as data, explicitly marked as untrusted
metadata rather than instructions. Output is a subset of catalog server ids plus
an optional rationale.

- The selection rubric requires the question to request an action or live data
  covered by the server's tools. Questions about documentation, concepts,
  configuration, or explanation return no server even when the topic overlaps.
- Any number of clearly matching servers may be returned, including zero.
- Unknown ids are dropped before mounting.
- Alternative: deterministic keyword matching. Rejected because metadata is
  natural-language and brittle to match lexically.
- Alternative: prompt-only guidance to the main model. Rejected because the MCP
  tools would still be mounted and reachable on ambiguous questions.

### Per-run toolset and instruction selection

`QAAgent` constructs its agent with only built-in tools and base instructions,
without MCP toolsets attached at construction. Each request resolves its
selected MCP toolsets and passes them as per-run toolsets; it also passes
`MCP_TOOLS_INSTRUCTION` for that run only when at least one MCP toolset is
mounted. Selected toolsets are already connected by the manager, so passing
them per run does not open new connections.

- Why: pydantic-ai supports per-run toolsets and instructions, so selection can
  be enforced rather than suggested.
- No MCP selected means no MCP tools and instructions equal to
  `prompts.system`, preserving the existing no-MCP-mount contract.

### Fail-closed routing

No clear match, classifier exception, timeout, malformed output, or all ids
unknown all resolve to "no MCP toolsets", log the decision or fallback reason,
and continue the run with document search. Classifier usage is recorded with a
dedicated phase alongside existing model usage.

## Risks / Trade-offs

- Extra LLM request per question adds latency and cost -> bounded single small
  structured call at temperature 0; reuse the configured generation model and
  record it in usage so overhead is visible.
- Server metadata may be sparse or absent -> classifier returns no match and
  document search answers, which is the safe default; routing logs make misses
  diagnosable.
- Prompt injection via malicious server metadata -> metadata is delimited and
  declared as data, output is restricted to catalog ids, and unknown ids are
  dropped.
- Metadata can go stale if a server changes its tools while connected ->
  restart/reconnect rebuilds the snapshot; live refresh can be added later.
- Overlap between documentation topics and MCP domains -> rubric explicitly
  prefers document search for explain/configure/how-to questions.

## Open Questions

None blocking. Whether to add optional per-server routing hints later can be
decided once real metadata quality is observed.
