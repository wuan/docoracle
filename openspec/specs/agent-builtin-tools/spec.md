# agent-builtin-tools Specification

## Purpose

Built-in tools that the DocOracle agent backend always has available, independent
of retrieval documents and external MCP servers.

## Requirements

### Requirement: Current time tool is always mounted

The agent backend SHALL mount an always-on built-in tool that reports the current
date and time. No configuration option may disable or remove this tool.

#### Scenario: Agent has the current time tool
- **WHEN** the agent backend is constructed
- **THEN** a current-time tool is mounted and callable

#### Scenario: MCP configuration cannot remove the tool
- **WHEN** the agent is constructed with any set of MCP servers
- **THEN** the current-time tool remains mounted

### Requirement: Configurable IANA timezone

The system SHALL expose `docoracle.agent.timezone` as an IANA timezone name,
defaulting to `UTC`, and validate the value during configuration loading.

#### Scenario: Timezone defaults to UTC
- **WHEN** configuration omits `docoracle.agent.timezone`
- **THEN** the effective timezone is `UTC`

#### Scenario: Valid IANA timezone is accepted
- **WHEN** configuration sets `docoracle.agent.timezone` to `Europe/Berlin`
- **THEN** configuration loading succeeds and the effective timezone is `Europe/Berlin`

#### Scenario: Invalid timezone is rejected
- **WHEN** configuration sets `docoracle.agent.timezone` to an unknown value
- **THEN** configuration loading fails with an error identifying the invalid timezone

### Requirement: Time output includes zone and UTC

A call to the current-time tool SHALL return the current date and time in the
configured timezone with its UTC offset and timezone name, together with the
corresponding UTC time.

#### Scenario: Configured zone with offset is reported
- **WHEN** the configured timezone is `Europe/Berlin` and the tool is called during
  winter time
- **THEN** the result reports a `+01:00` offset, the `Europe/Berlin` timezone name,
  and the corresponding UTC time

#### Scenario: UTC deployment reports UTC
- **WHEN** the configured timezone is `UTC` and the tool is called
- **THEN** the result reports a `+00:00` offset, the `UTC` timezone name, and matching
  local and UTC times

### Requirement: Engine backend is unaffected

The current-time tool and timezone setting SHALL apply only to the agent backend.
The engine backend MUST NOT mount tools or depend on agent timezone configuration.

#### Scenario: Engine ignores timezone configuration
- **WHEN** the backend is `engine` and `docoracle.agent.timezone` is set
- **THEN** the engine answers as before without contacting any tool
