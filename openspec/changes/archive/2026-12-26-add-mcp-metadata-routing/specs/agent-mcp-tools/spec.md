# Spec Delta

## ADDED Requirements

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

## MODIFIED Requirements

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
