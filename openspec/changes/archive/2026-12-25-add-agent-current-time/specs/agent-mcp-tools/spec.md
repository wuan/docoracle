# Spec Delta

## ADDED Requirements

### Requirement: Agent guidance for mounted MCP tools

When at least one MCP toolset is mounted, the agent instructions SHALL state that
the model may use mounted tools and that external results are referenced with
inline URLs. When no MCP toolset is mounted, the configured system prompt SHALL
remain unchanged.

#### Scenario: MCP tools are mounted
- **WHEN** the agent is constructed with one or more enabled MCP toolsets
- **THEN** its instructions permit using mounted tools and reference external
  results with inline URLs

#### Scenario: No MCP tools are mounted
- **WHEN** the agent is constructed with no MCP toolsets
- **THEN** its instructions are exactly the configured `prompts.system`

#### Scenario: Web search results are cited inline
- **WHEN** the model uses an MCP web-search tool to answer a question
- **THEN** the answer references the used web results with their URLs inline rather
  than expecting them to resolve as documentation citation labels
