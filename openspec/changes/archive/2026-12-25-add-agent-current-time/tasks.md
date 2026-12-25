# Tasks

## 1. Dependencies and Timezone Configuration

- [x] 1.1 Add `tzdata` to `pyproject.toml` dependencies and refresh `uv.lock`; verify dependency install resolves and `ZoneInfo("Europe/Berlin")` works in the project environment.
- [x] 1.2 Add `timezone` (default `"UTC"`) to `AgentConfig` in `src/docoracle/core/config.py` with IANA validation via `ZoneInfo`; verify tests cover omitted default, valid `Europe/Berlin`, and invalid timezone rejection naming the value.

## 2. Built-in Current Time Tool

- [x] 2.1 Implement `CurrentTimeTool` in `src/docoracle/backends/agent.py` with an injectable clock and output including zoned ISO datetime, timezone name, UTC offset, weekday, and UTC time; verify unit tests with a frozen winter clock report `+01:00`/`Europe/Berlin` and `+00:00`/`UTC` correctly.
- [x] 2.2 Mount `CurrentTimeTool` always-on in `QAAgent.__init__` alongside retrieval and summarization tools; verify tests assert it is mounted with and without MCP toolsets and that the engine backend remains unaffected.

## 3. Agent Guidance for MCP Tools

- [x] 3.1 Append the fixed mounted-tools instruction addendum to agent instructions only when MCP toolsets are present; verify tests assert unchanged instructions with no toolsets and inline-URL guidance when toolsets are mounted.
- [x] 3.2 Add agent documentation in `README.md` and `config.yaml` for `docoracle.agent.timezone`, the `get_current_time` tool, and the prompt-conflict note for custom prompts; verify documented timezone examples validate at config load.

## 4. MCP Web Search Example

- [x] 4.1 Add a concrete Brave Search MCP `stdio` example (`npx -y @brave/brave-search-mcp-server`, `BRAVE_API_KEY` via `${VAR}`) to `README.md` and `config.yaml`; verify the example YAML parses via the existing MCP config model and mentions the Node.js/API-key prerequisite.

## 5. Integration Verification

- [x] 5.1 Run the full test suite, linter, and type checker; verify all pass with no regressions to agent, MCP, or engine behavior.

## Workflow follow-up

- Archive the change after review requirements are satisfied and verify the archived specs.
