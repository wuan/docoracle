# agent-mcp-tools Specification

## Purpose

TBD - created by archiving change add-agent-mcp-tools. Update Purpose after archive.

## Requirements

<!-- Implementation note: the enabled entries are realised as pydantic-ai
     `MCPToolset`s built from FastMCP transports — `StdioTransport(command,
     args, env)` for `stdio` and `StreamableHttpTransport(url, headers)` for
     `streamable-http`. The requirements below describe behavior; class names
     are illustrative of the pinned pydantic-ai API, not a normative contract. -->

### Requirement: MCP server configuration

The system SHALL expose an `agent.mcp_servers` list in configuration, where each
entry names one MCP server and selects a transport of either `stdio` or
`streamable-http`. A `stdio` entry SHALL carry `command` (and optional `args` and
`env`); a `streamable-http` entry SHALL carry `url` (and optional `headers`). Each
entry SHALL default `enabled` to `true`. Each entry MUST carry only the fields of
its own transport, and server `name` values MUST be unique across the list.

#### Scenario: Stdio server is configured
- **WHEN** the configuration contains an entry with `transport: stdio` and a `command`
- **THEN** the entry is accepted and describes a stdio MCP server

#### Scenario: Streamable-http server is configured
- **WHEN** the configuration contains an entry with `transport: streamable-http` and a `url`
- **THEN** the entry is accepted and describes a streamable-http MCP server

#### Scenario: Enabled defaults to true
- **WHEN** an entry omits `enabled`
- **THEN** the entry is treated as enabled

#### Scenario: Empty list is valid
- **WHEN** the configuration omits `agent.mcp_servers`
- **THEN** the configuration is accepted with no MCP servers

### Requirement: MCP configuration validation

The system MUST reject invalid MCP configuration at load time with a clear error
rather than starting with a partial or malformed configuration. An unknown
transport, a `stdio` entry missing `command`, a `streamable-http` entry missing
`url`, and a duplicate server `name` MUST each fail configuration loading.

#### Scenario: Unknown transport is rejected
- **WHEN** an entry sets `transport` to an unsupported value
- **THEN** configuration loading fails with an error naming `stdio` and `streamable-http`

#### Scenario: Stdio entry missing command is rejected
- **WHEN** an entry sets `transport: stdio` and omits `command`
- **THEN** configuration loading fails with an error identifying the missing `command`

#### Scenario: Streamable-http entry missing url is rejected
- **WHEN** an entry sets `transport: streamable-http` and omits `url`
- **THEN** configuration loading fails with an error identifying the missing `url`

#### Scenario: Duplicate server name is rejected
- **WHEN** two entries share the same `name`
- **THEN** configuration loading fails with an error naming the duplicate

#### Scenario: Cross-transport fields are rejected
- **WHEN** a `stdio` entry supplies `url` or a `streamable-http` entry supplies `command`
- **THEN** configuration loading fails because each entry carries only its own transport's fields

### Requirement: Env-var resolution for MCP configuration

The system SHALL resolve `${VAR}` syntax in MCP `env` values and `headers` using
the same resolution applied to the rest of the configuration.

#### Scenario: Env value is resolved
- **WHEN** a stdio entry sets an `env` value of `${HA_URL}` and that variable is set
- **THEN** the resolved value is the environment variable's value

#### Scenario: Header value is resolved
- **WHEN** a streamable-http entry sets a `headers` value of `${TOKEN}` and that variable is set
- **THEN** the resolved value is the environment variable's value

### Requirement: Retrieval tool is always on

Under the agent backend the built-in retrieval tool MUST always be mounted and
available to the model. MCP configuration MUST NOT be able to remove, disable, or
replace the retrieval tool.

#### Scenario: Retrieval tool survives MCP configuration
- **WHEN** the agent is constructed with any set of MCP servers
- **THEN** the retrieval tool is mounted and callable

#### Scenario: No configuration disables retrieval
- **WHEN** a caller configures one or more MCP servers
- **THEN** there is no configuration path that removes the retrieval tool

### Requirement: MCP tools are available to the agent

The agent backend SHALL make the tools of the MCP servers selected for the
current run available to the model alongside the always-on built-in tools, so
the model can discover and call them. Unselected servers' tools MUST NOT be
available for that run, and a server with `enabled: false` MUST NOT be connected
and its tools MUST NOT be available.

#### Scenario: Enabled servers provide tools
- **WHEN** the agent runs with a selected enabled MCP server exposing tools
- **THEN** those tools are available to the model for that run and can be called

#### Scenario: Unselected servers are not exposed
- **WHEN** an enabled MCP server is not selected by routing for a run
- **THEN** none of its tools are available to the model for that run

#### Scenario: Disabled servers are skipped
- **WHEN** an MCP server entry sets `enabled: false`
- **THEN** the server is not connected and none of its tools are available

### Requirement: MCP metadata catalog

After enabled MCP servers are connected at startup, the system SHALL snapshot a
routing catalog containing, for each enabled server, its configured name, server
implementation info, server instructions if any, and the name, title, and
description of its model-visible tools. Disabled servers MUST NOT contribute to
the catalog.

#### Scenario: Enabled server metadata is captured
- **WHEN** an enabled MCP server is connected at startup
- **THEN** its configured name, implementation info, instructions, and model-visible tool descriptions are available for routing

#### Scenario: Disabled server is excluded from routing catalog
- **WHEN** an MCP server entry sets `enabled: false`
- **THEN** it is not contacted and contributes no catalog entry

#### Scenario: Hidden tools are excluded from metadata
- **WHEN** a server exposes tools that are not visible to the model
- **THEN** those tools do not contribute to the server's routing metadata

### Requirement: Metadata-based MCP routing

Before each agent run, the system SHALL classify the question against the MCP
metadata catalog and select any subset of servers whose metadata clearly covers
the request. A server MUST only be selected when the user asks for an action or
live data that its tools provide; questions about documentation, concepts, or
configuration MUST return no server even when the topic overlaps. Ambiguous or
uncertain matches MUST return no server.

#### Scenario: Question clearly matches a server
- **WHEN** a question clearly asks for an action or live data covered by one server's metadata
- **THEN** that server is selected for the run

#### Scenario: Question clearly matches multiple servers
- **WHEN** a question clearly matches the metadata of more than one server
- **THEN** all clearly matching servers are selected for the run

#### Scenario: Documentation question over overlapping topic
- **WHEN** a question asks how a topic works or how to configure it, even though a server's metadata mentions that topic
- **THEN** no MCP server is selected and the agent uses document search

#### Scenario: Uncertain match falls back to document search
- **WHEN** the classifier cannot clearly relate the question to any server's metadata
- **THEN** no MCP server is selected for the run

#### Scenario: Unknown server id is ignored
- **WHEN** the classifier returns an identifier not present in the catalog
- **THEN** that identifier is ignored and does not mount any toolset

### Requirement: Fail-closed routing fallback

If routing cannot produce a valid decision, including classifier error, timeout,
malformed output, or an empty selection, the agent MUST still answer the
question with document search and its built-in tools, and MUST NOT mount any MCP
toolsets for that run. Routing decisions, including selected servers or the
fallback reason, SHALL be logged.

#### Scenario: Classifier fails
- **WHEN** the routing classifier raises an error or times out
- **THEN** the run proceeds without MCP toolsets and the retrieval tool remains available

#### Scenario: Classifier output is malformed
- **WHEN** the routing classifier returns output that cannot be parsed as a valid selection
- **THEN** the run proceeds without MCP toolsets and falls back to document search

#### Scenario: Routing fallback is logged
- **WHEN** routing selects no server because of no match, uncertainty, or failure
- **THEN** a log entry records the fallback reason

### Requirement: Fail fast at startup

If any enabled MCP server fails to connect during agent construction, the system
MUST raise immediately with an error identifying the failing server and the
underlying cause, rather than constructing an agent with missing tools.

#### Scenario: Unreachable enabled server aborts construction
- **WHEN** an enabled MCP server cannot be connected while the agent is being built
- **THEN** construction raises an error naming the failing server and no agent is returned

#### Scenario: Disabled server does not abort construction
- **WHEN** a server is disabled and would otherwise be unreachable
- **THEN** construction succeeds without contacting it

### Requirement: Lenient at runtime

Once the agent is running, a tool call to an MCP server that fails MUST surface
the error to the model through pydantic-ai's normal tool-error handling and MUST
NOT crash the in-flight request.

#### Scenario: Server dies mid-tool-call
- **WHEN** an MCP tool call fails because its server has become unavailable
- **THEN** the error is returned to the model as a tool error and the request completes

### Requirement: Long-lived MCP lifecycle

MCP connections SHALL be long-lived and owned by the agent's entry point. For the
HTTP server the connections MUST persist across requests (opened at application
startup, closed at shutdown); for the CLI they MUST persist for the invocation.
Connections MUST NOT be opened or closed per request.

#### Scenario: Server connections persist across requests
- **WHEN** the HTTP server is running with enabled MCP servers and serves multiple requests
- **THEN** the MCP connections established at startup are reused rather than reopened per request

#### Scenario: Server connections close on shutdown
- **WHEN** the HTTP server shuts down
- **THEN** its MCP connections are closed

#### Scenario: CLI connections last for the invocation
- **WHEN** a CLI command runs with enabled MCP servers
- **THEN** the MCP connections are open for the command and closed when it finishes

### Requirement: Engine backend is unaffected

MCP integration SHALL apply only to the agent backend. The engine backend MUST NOT
construct MCP toolsets or depend on MCP configuration, and retrieval behavior MUST
be unchanged.

#### Scenario: Engine ignores MCP configuration
- **WHEN** the backend is `engine` and `agent.mcp_servers` is non-empty
- **THEN** no MCP server is contacted and the engine answers as before

### Requirement: Agent guidance for mounted MCP tools

When at least one MCP toolset is mounted, the agent instructions SHALL state that
the model may use mounted tools, that it only calls tools necessary to fulfill the
user's explicit request, that it must not perform unrequested tool actions or
extra configuration (such as timers, schedules, brightness, presets, or layouts
unless explicitly requested), that tools targeting named resources (such as a
device) require discovering and passing exact configured identifiers from the
server's listing tool rather than inferring them from hostnames or documentation
labels, that an intended target is passed explicitly instead of relying on a
tool's default target, that successful tool calls are treated as complete and not
repeated or overwritten by conflicting calls, that failed calls are corrected or
reported rather than retried in a loop, and that external results are referenced
with inline URLs. When no MCP toolset is mounted, the configured system prompt
SHALL remain unchanged.

#### Scenario: MCP tools are mounted
- **WHEN** the agent is constructed with one or more enabled MCP toolsets
- **THEN** its instructions permit using mounted tools, direct the model to use
  exact configured resource identifiers and explicit targets, and reference
  external results with inline URLs

#### Scenario: No MCP tools are mounted
- **WHEN** the agent is constructed with no MCP toolsets
- **THEN** its instructions are exactly the configured `prompts.system`

#### Scenario: Web search results are cited inline
- **WHEN** the model uses an MCP web-search tool to answer a question
- **THEN** the answer references the used web results with their URLs inline rather
  than expecting them to resolve as documentation citation labels

### Requirement: Agent run limits

The agent backend SHALL bound each run with configurable limits for model
requests (`docoracle.agent.max_requests`, default 12) and successful tool calls
(`docoracle.agent.max_tool_calls`, default 10). Both MUST reject non-positive
values at configuration load. Exceeding either limit MUST fail with a clear
error naming the configured limits rather than looping indefinitely.

#### Scenario: Runaway tool-call loop is stopped
- **WHEN** the model keeps calling tools without producing a final answer
- **THEN** the run stops once the configured request or tool-call limit is
  exceeded and raises an error naming the limits

#### Scenario: Limits are configurable and validated
- **WHEN** configuration sets `max_requests` or `max_tool_calls` to a
  non-positive value
- **THEN** configuration loading fails

### Requirement: Duplicate tool-call guard

Within a single run, an identical tool call (same tool name and arguments) SHALL
not execute more than once. When the model repeats such a call, the guard MUST
return the cached result (or the prior failure notice) without running the tool
again and MUST remove function tools from the next model request so the model
answers with the results already gathered.

#### Scenario: Repeated identical call is skipped
- **WHEN** the model repeats the same tool call with identical arguments in one
  run
- **THEN** the tool executes only once and the model is forced to answer without
  further tool access

#### Scenario: Repeated failing call is not retried
- **WHEN** a tool call fails and the model repeats the same call with identical
  arguments
- **THEN** the tool is not invoked again and the model is forced to answer or
  report the failure
